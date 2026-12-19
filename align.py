"""Align a solo chant recording to its score, note by note.

1. Audio features: split off the percussion (HPSS), track the voice's pitch (pYIN) and its loudness.
2. Key: find how far the singer is transposed from the score (pitch histograms, then octave).
3. Coarse pass: DTW between the score's pitch line and the sung pitch line, free at both ends of the audio,
   so it also finds where the hymn starts.
4. Fine pass: a note-by-note dynamic programme near the coarse path. Each note is a segment; the cost
   rewards frames sung at the note's pitch, starts at onsets (pitch moves, a syllable's loudness rises after a
   consonant dip), and lengths close to what the local tempo predicts. Repeated notes on the same pitch are
   told apart by those onsets.
"""
from __future__ import annotations

import numpy as np
import librosa

import score as score_mod
import smooth as smooth_mod

SR = 22050
HOP = 256                 # 11.6 ms frames for the fine pass
COARSE = 4                # coarse pass uses every 4th frame (46 ms)
GRID = 0.25               # coarse score grid, in quarter notes


# ---------------------------------------------------------------- features

def load_audio(path: str) -> np.ndarray:
    """Any format ffmpeg reads (m4a, mp3, wav...), as mono float32 at SR."""
    import subprocess
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


class Features:
    def __init__(self, path: str):
        y = load_audio(path)
        self.duration = len(y) / SR
        yh, yp = librosa.effects.hpss(y)
        f0, _, vprob = librosa.pyin(yh, fmin=65, fmax=800, sr=SR, hop_length=HOP, frame_length=2048)
        self.midi = librosa.hz_to_midi(f0)                      # NaN where unvoiced
        self.vprob = np.nan_to_num(vprob)
        n = len(self.midi)
        rms = librosa.feature.rms(y=yh, hop_length=HOP, frame_length=1024)[0][:n]
        self.loud = librosa.amplitude_to_db(rms + 1e-6, ref=np.max)  # dB, voice only
        self.t = np.arange(n) * HOP / SR
        self.n = n
        self._onsets()

    def _onsets(self):
        """How much each frame looks like the start of a sung note, 0..1."""
        n = self.n
        loud = self.loud
        # syllable onset: loudness rising out of a dip (a consonant or a breath)
        k = 6  # ~70 ms
        prev_min = np.array([loud[max(0, i - k):i + 1].min() for i in range(n)])
        next_max = np.array([loud[i:i + k + 1].max() for i in range(n)])
        rise = np.clip((next_max - prev_min - 3.0) / 12.0, 0, 1)
        # pitch onset: the pitch a little later differs from the pitch a little before
        m = self.midi.copy()
        voiced = self.vprob > 0.3
        m[~voiced] = np.nan
        before = _nanmedian_window(m, -8, -1)
        after = _nanmedian_window(m, 1, 8)
        jump = np.abs(after - before)
        pitch_on = np.clip((np.nan_to_num(jump, nan=0.0) - 0.5) / 1.5, 0, 1)
        # voicing onset: unvoiced before, voiced after
        vb = _mean_window(voiced.astype(float), -6, -1)
        va = _mean_window(voiced.astype(float), 1, 6)
        voice_on = np.clip(va - vb, 0, 1)
        o = np.maximum.reduce([rise, pitch_on, voice_on])
        # keep local peaks only, so each onset is one frame wide
        peak = (o >= np.roll(o, 1)) & (o >= np.roll(o, -1))
        self.onset = np.where(peak, o, 0.0)
        self.onset_raw = o


def _nanmedian_window(x, a, b):
    n = len(x)
    out = np.full(n, np.nan)
    idx = np.arange(n)
    stack = np.stack([x[np.clip(idx + d, 0, n - 1)] for d in range(a, b + 1)])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = np.nanmedian(stack, axis=0)
    return out


def _mean_window(x, a, b):
    n = len(x)
    idx = np.arange(n)
    return np.mean(np.stack([x[np.clip(idx + d, 0, n - 1)] for d in range(a, b + 1)]), axis=0)


# ---------------------------------------------------------------- key

def transposition(feat: Features, notes) -> float:
    """Semitones to add to the score's pitches to reach the sung ones."""
    w = feat.vprob > 0.5
    sung = feat.midi[w]
    sung = sung[np.isfinite(sung)]
    bins = np.arange(0, 12, 0.1)
    hs, _ = np.histogram(np.mod(sung, 12), bins=np.append(bins, 12))
    hn = np.zeros_like(hs, dtype=float)
    for n in notes:
        hn[int(round((n.midi % 12) / 0.1)) % len(bins)] += n.duration
    hs = np.convolve(np.r_[hs[-5:], hs, hs[:5]], np.ones(5), "same")[5:-5]
    hn = np.convolve(np.r_[hn[-5:], hn, hn[:5]], np.ones(5), "same")[5:-5]
    scores = [np.dot(np.roll(hn, k), hs) for k in range(len(bins))]
    pc_shift = bins[int(np.argmax(scores))]
    score_med = np.median([n.midi for n in notes])
    sung_med = np.median(sung)
    octs = np.round((sung_med - score_med - pc_shift) / 12)
    return pc_shift + 12 * octs


# ---------------------------------------------------------------- coarse DTW

def _pitch_cost(sung, voiced_p, target, cap=3.0):
    """Cost of hearing `sung` (midi, NaN if unvoiced) when the score says `target`, 0..1.

    An octave off costs a little more than a match but much less than a wrong note: pitch trackers slip by
    octaves, and singers take a note an octave down when it is out of their range.
    """
    d = np.abs(sung[None, :] - target[:, None])
    d = np.minimum(d, np.abs(d - 12) + 0.5)
    d = np.minimum(np.nan_to_num(d, nan=cap), cap) / cap
    # unvoiced frames cost a flat 0.45 wherever they are; voiced frames pay the pitch distance
    return voiced_p[None, :] * d + (1 - voiced_p[None, :]) * 0.45


def singing_end(feat: Features) -> float:
    """When the voice stops: the last frame that is voiced and within 30 dB of the loudest."""
    v = np.where((feat.vprob > 0.5) & (feat.loud > -30))[0]
    return float(feat.t[v[-1]]) if len(v) else feat.duration


def coarse_dtw(feat, notes, shift, start_hint=None, end_hint=None, spq=None, slack=3.0, w_tempo=0.15,
               w_breath=0.6):
    """DTW of the score, on a grid of GRID quarter notes, over the audio.

    Each grid step costs the mean of its frames' costs, so the path can't win by covering less audio.
    start_hint / end_hint (s) pin the first note's start and the last note's end to within `slack`.
    spq (seconds per quarter): when given, each step also pays for straying from that tempo, and steps may be
    0.5x to 2x its length; this stops the path from racing through a passage sung differently from the
    score to reach a later verse with the same tune. Returns note starts (s), the end (s), mean step cost.
    """
    end_q = notes[-1].onset + notes[-1].duration
    grid = np.arange(notes[0].onset, end_q, GRID)
    ni = np.searchsorted([n.onset for n in notes], grid, side="right") - 1
    target = np.array([notes[i].midi for i in ni], float) + shift
    m = feat.midi[::COARSE]
    vp = np.where(np.isfinite(m), feat.vprob[::COARSE], 0.0)
    C = _pitch_cost(m, vp, target)
    # A note can't start in a breath: the first grid step of each note pays extra for its unvoiced frames.
    # Breaths then go to the end of the note before, as singers take them.
    first = np.r_[True, ni[1:] != ni[:-1]]
    C = C + np.where(first[:, None], w_breath * (1 - vp)[None, :], 0.0)
    S, T = C.shape
    fr = COARSE * HOP / SR                          # seconds per coarse frame
    tt = np.arange(T + 1) * fr
    start_ok = np.ones(T + 1, bool) if start_hint is None else np.abs(tt - start_hint) <= slack
    end_ok = np.ones(T + 1, bool) if end_hint is None else np.abs(tt - end_hint) <= slack

    if spq is None:
        # no tempo yet: allow 1/3x..2x the score's marked tempo, no penalty
        base = GRID * 0.6 / fr
        lo, hi = max(1, int(np.floor(base * 0.5))), int(np.ceil(base * 3.0))
        pen = lambda L: 0.0
    else:
        base = GRID * spq / fr
        lo, hi = max(1, int(np.floor(base * 0.5))), int(np.ceil(base * 2.0))
        pen = lambda L: w_tempo * np.log(L / base) ** 2

    cs = np.cumsum(np.c_[np.zeros(S), C], axis=1)
    idx = np.arange(T + 1)
    D = np.full((S, T + 1), np.inf)                 # D[s, t]: grid step s ends at frame t (exclusive)
    B = np.zeros((S, T + 1), np.int32)
    prev = None
    for s in range(S):
        best = np.full(T + 1, np.inf)
        bl = np.zeros(T + 1, np.int32)
        for L in range(lo, hi + 1):
            st = idx - L
            okk = st >= 0
            stc = np.clip(st, 0, T)
            if s == 0:
                base_cost = np.where(start_ok[stc], 0.0, np.inf)
            else:
                base_cost = prev[stc]
            val = np.where(okk, base_cost + (cs[s, idx] - cs[s, stc]) / L + pen(L), np.inf)
            better = val < best
            best = np.where(better, val, best)
            bl = np.where(better, L, bl)
        D[s] = best
        B[s] = bl
        prev = best
    final = np.where(end_ok, D[-1], np.inf)
    end = int(np.argmin(final))
    step_start = np.zeros(S, int)
    t = end
    for s in range(S - 1, -1, -1):
        t = t - B[s, t]
        step_start[s] = t
    step_t = step_start * fr
    starts = np.array([step_t[np.searchsorted(grid, n.onset - 1e-9)] for n in notes])
    return starts, end * fr, final[end] / S


# ---------------------------------------------------------------- fine pass

def fine(feat: Features, notes, shift: float, coarse_starts, coarse_end, *, window=0.6,
         w_pitch=1.0, w_unvoiced=0.45, w_onset=4.0, w_dur=3.0, cap=2.5, w_silent_start=3.0):
    """Note-by-note segmentation near the coarse path. Returns start times and the end of the last note.

    Besides pitch, onsets and length, a note pays w_silent_start times the unvoiced share of its first 120 ms, so
    it starts where the voice does rather than in a breath.
    """
    n_notes = len(notes)
    fps = SR / HOP
    T = feat.n
    tgt = np.array([n.midi for n in notes], float) + shift

    # local tempo from the coarse path (seconds per quarter), smoothed over ~8 notes
    on_q = np.array([n.onset for n in notes] + [notes[-1].onset + notes[-1].duration])
    on_s = np.r_[coarse_starts, coarse_end]
    spq = np.empty(n_notes)
    for i in range(n_notes):
        a, b = max(0, i - 6), min(n_notes, i + 7)
        spq[i] = (on_s[b] - on_s[a]) / max(on_q[b] - on_q[a], 1e-6)
    expected = np.array([n.duration for n in notes]) * spq * fps   # frames

    # per-note frame costs as prefix sums, computed only over each note's reachable range
    W = int(round(window * fps))
    cand = [np.clip(np.arange(int(round(s * fps)) - W, int(round(s * fps)) + W + 1), 0, T - 1)
            for s in on_s]
    cand = [np.unique(c) for c in cand]

    m = feat.midi
    vp = np.where(np.isfinite(m), feat.vprob, 0.0)
    onset = feat.onset
    k = int(round(0.12 * fps))
    unv_ahead = np.convolve(1 - vp, np.ones(k) / k, "full")[k - 1:k - 1 + T]   # unvoiced share of [f, f+k)
    start_pen = w_silent_start * unv_ahead

    INF = 1e18
    # D over candidates of boundary i (start of note i); boundary n_notes = end of the last note
    D_prev = np.zeros(len(cand[0])) - w_onset * onset[cand[0]]
    back = []
    for i in range(n_notes):
        a_c = cand[i]
        b_c = cand[i + 1]
        lo_f, hi_f = a_c.min(), b_c.max() + 1
        seg = m[lo_f:hi_f]
        d = np.minimum(np.nan_to_num(np.abs(seg - tgt[i]), nan=cap), cap) / cap
        fc = w_pitch * vp[lo_f:hi_f] * d ** 2 * 2 + w_unvoiced * (1 - vp[lo_f:hi_f]) * 0.9
        cs = np.r_[0.0, np.cumsum(fc)]
        A = a_c[:, None] - lo_f
        Bn = b_c[None, :] - lo_f
        L = (b_c[None, :] - a_c[:, None]).astype(float)
        valid = L >= max(2, 0.25 * expected[i])
        segc = cs[np.clip(Bn, 0, len(cs) - 1)] - cs[np.clip(A, 0, len(cs) - 1)]
        dur = w_dur * np.log(np.maximum(L, 1) / expected[i]) ** 2
        tot = D_prev[:, None] + segc + dur + start_pen[a_c][:, None]
        tot = np.where(valid, tot, INF)
        arg = np.argmin(tot, axis=0)
        D_cur = tot[arg, np.arange(len(b_c))]
        if i + 1 < n_notes:
            D_cur = D_cur - w_onset * onset[b_c]
        back.append(arg)
        D_prev = D_cur
    j = int(np.argmin(D_prev))
    idx = [cand[n_notes][j]]
    for i in range(n_notes - 1, -1, -1):
        j = back[i][j]
        idx.append(cand[i][j])
    idx = idx[::-1]
    t = np.array(idx) / fps
    return t[:-1], t[-1]


# ---------------------------------------------------------------- top level

def align(audio_path: str, xml_path: str, start_hint: float | None = None, end_hint: float | None = None,
          feat: Features | None = None, smoothing: float = 1.0):
    """start_hint: when the first note is sung (s), if known. end_hint: when the last note ends (s); by default
    when the voice stops. smoothing: how steady the cursor's pace is kept (see smooth.py); 0 leaves each mark on
    the singer's syllable. Returns the smoothed marks as 'starts' and the unsmoothed ones as 'aligned'."""
    sc = score_mod.parse(xml_path)
    notes = [n for n in sc.notes if n.midi is not None]
    feat = feat or Features(audio_path)
    shift = transposition(feat, notes)
    end = end_hint if end_hint is not None else singing_end(feat)
    # pass 1: where does the hymn start? No tempo assumption and a free end: the opening is found well this
    # way, though later verses with a repeated tune can be skipped (pass 2 deals with those).
    s1, _, _ = coarse_dtw(feat, notes, shift, start_hint=start_hint)
    start = s1[0]
    spq = (end - start) / (notes[-1].onset + notes[-1].duration - notes[0].onset)
    # pass 2: with that tempo as a guide
    cs, ce, cq = coarse_dtw(feat, notes, shift, start_hint=start, end_hint=end, spq=spq, slack=1.0)
    fs, fe = fine(feat, notes, shift, cs, ce)
    ss, se = fs, fe
    if smoothing > 0:
        w = smooth_mod.confidence(feat, notes, shift, fs, fe)
        ss, se = smooth_mod.smooth(fs, fe, notes, w, smooth_mod.breaths(feat, fs), lam=smoothing)
    return dict(score=sc, notes=notes, feat=feat, shift=shift, coarse=cs, coarse_end=ce, coarse_cost=cq,
                aligned=fs, aligned_end=fe, starts=ss, end=se, spq=spq, pass1=s1)
