"""An answer key that needs no hand timing: note changes the audio itself pins down.

Where the score steps by 2+ semitones between two notes and the singer is heard holding the first pitch
and then the second (each within a semitone of the score, for at least 80 ms), the change happens where the
sung pitch crosses the midpoint between them. Only such notes are scored; held or repeated pitches, and
passages sung differently from the score, are left out, so this checks part of the hymn only.
"""
from __future__ import annotations

import numpy as np


def build(feat, notes, shift, guesses, search=1.0, win=0.15, tol=1.2, max_gap=0.06):
    """guesses: arrays of candidate start times (one per note) that bound where to look.

    Frames are labelled 'a' (near the earlier note's pitch) or 'b' (near the later one's). A change is kept when
    the `win` seconds before it are mostly 'a' and the `win` after are mostly 'b', with at most `max_gap` of
    other frames between the last 'a' and the first 'b'. The key time is the first 'b' frame: where the new
    pitch is reached.
    """
    fps = 1.0 / (feat.t[1] - feat.t[0])
    W = int(round(win * fps))
    G = int(round(max_gap * fps))
    m = np.where(feat.vprob > 0.5, feat.midi, np.nan)
    key = {}
    for i in range(1, len(notes)):
        a, b = notes[i - 1].midi + shift, notes[i].midi + shift
        if abs(b - a) < 2:
            continue
        lo = min(g[i] for g in guesses) - search
        hi = max(g[i] for g in guesses) + search
        f0, f1 = np.searchsorted(feat.t, [lo, hi])
        seg = m[max(0, f0 - W):min(len(m), f1 + W)]
        off = max(0, f0 - W)
        la = np.abs(seg - a) < min(tol, abs(b - a) / 2)
        lb = np.abs(seg - b) < min(tol, abs(b - a) / 2)
        best = None
        for f in range(W, len(seg) - W):
            if not lb[f] or lb[f - 1]:
                continue                      # f must start a run of 'b'
            prev_a = np.where(la[max(0, f - G - 1):f])[0]
            if len(prev_a) == 0:
                continue                      # the old pitch must be heard just before
            before, after = la[f - W:f].mean(), lb[f:f + W].mean()
            if before >= 0.6 and after >= 0.6 and lb[f - W:f].mean() < 0.15 and la[f:f + W].mean() < 0.15:
                s = before + after
                if best is None or s > best[0]:
                    if best is not None and s < best[0] + 0.2:
                        best = (s, None)      # two similar candidates: ambiguous
                    else:
                        best = (s, f)
        if best is not None and best[1] is not None:
            key[i] = float(feat.t[off + best[1]])
    return key


def score(key, starts):
    idx = np.array(sorted(key))
    d = np.array([starts[i] - key[i] for i in idx])
    return idx, d
