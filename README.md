# score-sync

Syncs a solo chant recording to its MuseScore score and writes Mark Sync marks: one mark per sung note,
`[time, page, x, y]`, with x/y on the notehead in the PDF.

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # also needs ffmpeg and poppler (pdfinfo)
.venv/bin/python sync.py --audio "Hymn, Singer.m4a" --score "Hymn.musicxml" --pdf "Hymn score.pdf" --out out/final
```

Inputs: the recording (anything ffmpeg reads), the MusicXML exported from MuseScore, and the PDF printed from the
same MuseScore file (positions come from the MusicXML's layout, so the two must match).

Outputs: `<name>.taps.json` (marks), `<name>.marksync` (import into My Hymns; its own project, "(score-sync)"),
`<name>.check.tsv` (every note; `check` marks the ones worth a listen).

How it works (align.py): percussion is split off, the voice's pitch is tracked (pYIN), and the singer's key is
found from pitch histograms. A DTW over the score finds where the hymn starts; a second DTW, guided by the overall
tempo and pinned to where the voice stops, lays out the whole score; a note-by-note pass then places each start on
the pitch change or syllable onset nearby. Notes can't start in a breath.

No machine learning: no trained model and no training data. It is pitch tracking (pYIN), dynamic time warping,
dynamic programming and least squares. Its weights were hand-tuned on one recording so far.

Smoothing (smooth.py): singers stretch and rush notes, so marks placed on each syllable make a stepping cursor
jerky. The marks are then pulled to a steady pace, held firmly where the audio clearly shows a note change and
loosely where it doesn't; breaths stay as pauses. `--smooth 0` turns this off, higher values make it steadier.

`evaluate.py` compares with a reference marks file; `plot.py` draws sung pitch against two sets of marks.

## License

MIT
