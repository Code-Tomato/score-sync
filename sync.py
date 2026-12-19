"""Sync a recording to its score and write Mark Sync marks.

    python sync.py --audio "Hymn, Singer.m4a" --score "Hymn.musicxml" --pdf "Hymn score.pdf" --out out/

Writes, in --out:
  <name>.taps.json   the marks (Mark Sync format v2): one per sung note, [time, page, x, y]
  <name>.marksync    a backup to import into My Hymns (PDF + audio + marks), under its own project id
  <name>.check.tsv   one row per note, with the ones worth checking by ear flagged

The MusicXML must be exported from the same MuseScore file, with the same layout, as the PDF: the marks'
positions come from its layout data.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess

import numpy as np

import align
import evaluate
import marksync


def pdf_pages(path: str) -> int | None:
    try:
        out = subprocess.run(["pdfinfo", path], capture_output=True, text=True, check=True).stdout
        return int(re.search(r"Pages:\s+(\d+)", out).group(1))
    except Exception:
        return None


def off_pitch(feat, notes, shift, starts, end):
    """Per note: how far (semitones) the pitch sung during it sits from the score's, by median; 0 if too little
    of it is voiced to tell."""
    b = np.r_[starts, end]
    out = np.zeros(len(notes))
    for i, n in enumerate(notes):
        lo, hi = np.searchsorted(feat.t, [b[i], b[i + 1]])
        m = feat.midi[lo:hi]
        v = (feat.vprob[lo:hi] > 0.5) & np.isfinite(m)
        if v.sum() >= max(4, 0.3 * (hi - lo)):
            out[i] = abs(np.median(m[v]) - (n.midi + shift))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--score", required=True, help="MusicXML exported from MuseScore")
    ap.add_argument("--pdf", required=True, help="the score PDF printed from the same MuseScore file")
    ap.add_argument("--out", default="out")
    ap.add_argument("--name", help="hymn name in Mark Sync (default: the PDF's name)")
    ap.add_argument("--track", help="recording's display name (default: the audio's name)")
    ap.add_argument("--start", type=float, help="when the first note is sung, in seconds, if the search misses it")
    ap.add_argument("--end", type=float, help="when the last note ends, in seconds (default: when the voice stops)")
    ap.add_argument("--smooth", type=float, default=1.0,
                    help="how steady to keep the cursor's pace (default 1; 0 puts each mark on the syllable as sung)")
    ap.add_argument("--folder", action="append", default=[], help="Mark Sync folder (repeatable)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    pdf_file = os.path.basename(a.pdf)
    name = a.name or re.sub(r"\s*score$", "", os.path.splitext(pdf_file)[0], flags=re.I)
    track = a.track or os.path.splitext(os.path.basename(a.audio))[0]

    r = align.align(a.audio, a.score, start_hint=a.start, end_hint=a.end, smoothing=a.smooth)
    sc, notes, feat = r["score"], r["notes"], r["feat"]
    n_pdf = pdf_pages(a.pdf)
    if n_pdf is not None and n_pdf != sc.pages:
        raise SystemExit(f"The PDF has {n_pdf} pages but the MusicXML lays out {sc.pages}: export both from the "
                         "same MuseScore file.")
    starts = r["starts"]
    points = [[round(float(t), 3), n.page, round(n.x, 4), round(n.y, 4)] for t, n in zip(starts, notes)]

    base = os.path.join(a.out, name)
    marksync.write_marks(base + ".taps.json", name=name, pdf=pdf_file, pages=sc.pages,
                         tracks=[{"name": track, "audio": os.path.basename(a.audio), "points": points}],
                         folders=a.folder)
    marksync.write_backup(base + ".marksync", project_id=re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") + "-score-sync",
                          name=name + " (score-sync)", pdf_path=a.pdf, pdf_name=pdf_file, pages=sc.pages,
                          tracks=[{"name": track, "audio_path": a.audio, "points": points}], folders=a.folder)

    # notes worth a listen: the singer holds a pitch other than the score's (a variant, or a mark in the wrong
    # place), or the coarse and fine passes put the note more than 0.3 s apart
    fit = evaluate.pitch_fit(feat, notes, r["shift"], starts, r["end"])
    off = off_pitch(feat, notes, r["shift"], starts, r["end"])
    moved = np.abs(r["aligned"] - r["coarse"])
    flag = (off > 1.5) | (moved > 0.3)
    with open(base + ".check.tsv", "w") as fh:
        fh.write("note\tmeasure\tlyric\tsyllable\tpitch\ttime\tpage\tx\ty\tpitch_fit\toff_pitch\tcheck\n")
        for i, (n, p) in enumerate(zip(notes, points)):
            fh.write(f"{i + 1}\t{n.measure}\t{n.lyric}\t{n.lyric2}\t{n.midi}\t{p[0]:.3f}\t{p[1]}\t{p[2]}\t{p[3]}\t"
                     f"{fit[i]:.2f}\t{off[i]:.1f}\t{'check' if flag[i] else ''}\n")

    print(f"{name}: {len(points)} marks, {points[0][0]:.2f}s to {r['end']:.2f}s, singer {r['shift']:+.1f} semitones "
          f"from the score, {r['spq'] * 1:.2f}s a quarter note on average")
    print(f"{int(flag.sum())} marks flagged to check (see {base}.check.tsv)")
    print(f"wrote {base}.taps.json and {base}.marksync")


if __name__ == "__main__":
    main()
