"""Compare our note starts with another set of marks (a reference .marksync or marks JSON), and score both
against the audio itself.

    python evaluate.py --audio A.m4a --score S.musicxml --marks reference.marksync [--start SECONDS]

Pitch fit: for each note, the share of its voiced frames (from its mark to the next) sung within a semitone
of the score's pitch. It only says the marks bracket the right sung note; it can't see a mark that is early or
late by part of a syllable on a repeated pitch.
"""
from __future__ import annotations

import pickle
import sys
import os

import numpy as np

import align
import marksync


def pitch_fit(feat, notes, shift, starts, end):
    bounds = np.r_[starts, end]
    fit = []
    for i, n in enumerate(notes):
        a, b = np.searchsorted(feat.t, [bounds[i], bounds[i + 1]])
        m = feat.midi[a:b]
        v = (feat.vprob[a:b] > 0.5) & np.isfinite(m)
        if v.sum() < 2:
            fit.append(np.nan)
            continue
        fit.append(np.mean(np.abs(m[v] - (n.midi + shift)) < 1.0))
    return np.array(fit)


def load_features(audio):
    """Audio features, cached in out/features.pkl (delete it when switching recordings)."""
    os.makedirs("out", exist_ok=True)
    cache = "out/features.pkl"
    if os.path.exists(cache):
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    f = align.Features(audio)
    with open(cache, "wb") as fh:
        pickle.dump(f, fh)
    return f


def report(label, d):
    a = np.abs(d)
    print(f"{label:28s} median {np.median(a):.3f}s  <=0.1s {np.mean(a <= .1):5.1%}  <=0.25s {np.mean(a <= .25):5.1%}"
          f"  <=0.5s {np.mean(a <= .5):5.1%}  mean signed {np.mean(d):+.3f}s")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--score", required=True)
    ap.add_argument("--marks", required=True, help="reference marks: a .marksync backup or marks JSON")
    ap.add_argument("--track", help="which track in the reference (default: the first)")
    ap.add_argument("--start", type=float)
    a = ap.parse_args()
    tracks = marksync.tracks_from(a.marks)
    ref = np.array(tracks[a.track] if a.track else next(iter(tracks.values())))
    feat = load_features(a.audio)
    r = align.align(a.audio, a.score, start_hint=a.start, feat=feat)
    notes, shift = r["notes"], r["shift"]
    if len(ref) != len(notes):
        raise SystemExit(f"the reference has {len(ref)} marks for {len(notes)} sung notes: can't pair them by order")
    print(f"transposition {shift:+.1f} semitones; first note {r['starts'][0]:.2f}s, end {r['end']:.2f}s")
    rt = ref[:, 0]
    report("coarse vs reference", r["coarse"] - rt)
    report("aligned vs reference", r["aligned"] - rt)
    report("smoothed vs reference", r["starts"] - rt)
    for label, st in [("reference", rt), ("ours", r["starts"])]:
        f = pitch_fit(feat, notes, shift, st, r["end"])
        print(f"pitch fit {label:9s} mean {np.nanmean(f):.3f}  notes under 50%: {np.nansum(f < .5)}")
    np.savez("out/result.npz", starts=r["starts"], end=r["end"], coarse=r["coarse"], aligned=r["aligned"], ref=rt,
             shift=shift)
