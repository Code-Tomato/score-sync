"""Smooth the marks so the cursor moves at a steady pace, bending only where the audio is clear.

The aligner places each mark on the singer's syllable, and singers stretch and rush notes far more than the
written rhythm shows; with a cursor that steps from mark to mark that looks jerky. This finds new times s_i
that minimise

    sum_i  w_i (s_i - t_i)^2                                     stay near the aligned mark t_i
  + lam * sum_i ((s_{i+1}-s_i)/q_i - (s_i-s_{i-1})/q_{i-1})^2      keep the pace (s per quarter) steady

where q_i is note i's written length. w_i is large where the audio pins the note down (a clear change to the
written pitch) and small where it doesn't (repeated pitches, notes sung off the written pitch, little voice).
Breaths are real pauses, not jitter: the note before a breath may stretch without paying for it.
"""
from __future__ import annotations

import numpy as np


def confidence(feat, notes, shift, starts, end):
    """Per mark, 0.1..4: how firmly the audio places it."""
    fps = 1.0 / (feat.t[1] - feat.t[0])
    k = int(round(0.12 * fps))
    m = np.where(feat.vprob > 0.5, feat.midi, np.nan)
    w = np.ones(len(notes))
    b = np.r_[starts, end]
    alts = [(n.midi,) for n in notes]
    for i, n in enumerate(notes):
        f = int(round(starts[i] * fps))
        after = m[f:f + k]
        before = m[max(0, f - k):f]
        near = lambda seg, pitches: (np.isfinite(seg).sum() >= k // 2 and
                                     min(abs(np.nanmedian(seg) - (p + shift)) for p in pitches) < 1.0)
        lo, hi = np.searchsorted(feat.t, [b[i], b[i + 1]])
        seg = m[lo:hi]
        voiced = np.isfinite(seg).mean() if hi > lo else 0
        on_pitch = voiced > 0.3 and min(abs(np.nanmedian(seg) - (p + shift)) for p in alts[i]) < 1.5
        if not on_pitch:
            w[i] = 0.1                       # the singer isn't on a written pitch here: the mark is a guess
        elif i > 0 and abs(notes[i].midi - notes[i - 1].midi) >= 1 and near(after, alts[i]) and near(before, alts[i - 1]):
            w[i] = 4.0                       # heard moving from the last note's pitch to this one's
        elif i > 0 and notes[i].midi == notes[i - 1].midi:
            w[i] = 0.5                       # same pitch again: only the syllable onset places it
    return w


def breaths(feat, starts, min_gap=0.25):
    """Indices i where the singer breathes (an unvoiced gap of min_gap or more) just before note i."""
    fps = 1.0 / (feat.t[1] - feat.t[0])
    v = feat.vprob > 0.3
    out = set()
    for i in range(1, len(starts)):
        a, c = int(round(starts[i - 1] * fps)), int(round(starts[i] * fps))
        run = best = 0
        for x in v[a:c]:
            run = 0 if x else run + 1
            best = max(best, run)
        if best >= min_gap * fps:
            out.add(i)
    return out


def smooth(starts, end, notes, weights, breath_before=(), lam=1.0):
    """New start times (and end) for the notes; see the module notes. lam sets how steady the pace is."""
    n = len(notes)
    t = np.r_[starts, end]                     # n+1 points: each start, then the last note's end
    q = np.array([x.duration for x in notes])  # written length of the gap from point i to i+1
    w = np.r_[weights, 4.0]                    # the end of the singing is well known
    rows, rhs = [], []
    # data terms
    A = np.diag(np.sqrt(w))
    b = np.sqrt(w) * t
    # pace terms: pace_i = (s_{i+1}-s_i)/q_i ; penalise pace_i - pace_{i-1}
    P = []
    for i in range(1, n):
        if i in breath_before or (i + 1) in breath_before:
            continue          # gap i-1 or gap i ends in a breath: its length is the singer's, not jitter
        r = np.zeros(n + 1)
        r[i + 1] += 1 / q[i]
        r[i] -= 1 / q[i]
        r[i] -= 1 / q[i - 1]
        r[i - 1] += 1 / q[i - 1]
        P.append(r)
    P = np.array(P) * np.sqrt(lam)
    M = np.vstack([A, P])
    y = np.r_[b, np.zeros(len(P))]
    s = np.linalg.lstsq(M, y, rcond=None)[0]
    # keep the order, with at least 60 ms per note
    for i in range(1, n + 1):
        s[i] = max(s[i], s[i - 1] + 0.06)
    return s[:-1], s[-1]


def pace_change(starts, notes):
    """Median and 90th percentile of the note-to-note change in pace, as a fraction."""
    dq = np.array([x.duration for x in notes[:-1]])
    spq = np.diff(starts) / dq
    j = np.abs(np.diff(np.log(spq)))
    return float(np.median(j)), float(np.percentile(j, 90))
