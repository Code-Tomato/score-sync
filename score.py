"""Read a MuseScore MusicXML export: the notes in time order, with their place on the PDF page.

Each note gets its start and length in quarter notes, its MIDI pitch, and the page / x / y where it sits,
x and y as fractions of the page (the same convention as Mark Sync's marks). Positions come from MuseScore's
layout data in the file (page margins, system distances, measure widths, note default-x), so they match the
PDF MuseScore printed from the same score.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
STAFF_HEIGHT = 40.0  # tenths: a five-line staff is four spaces of 10 tenths


@dataclass
class Note:
    index: int
    measure: str
    onset: float          # quarter notes from the start of the score
    duration: float       # quarter notes
    midi: int | None      # None for a rest
    page: int
    x: float              # 0..1 across the page (notehead centre)
    y: float              # 0..1 down the page (middle of the staff)
    lyric: str = ""       # first lyric line (Coptic)
    lyric2: str = ""      # second lyric line (transliteration)
    tied_from: bool = False


@dataclass
class Score:
    notes: list[Note]
    pages: int
    tempo: float          # quarter notes a minute, from the score's first tempo mark
    page_w: float
    page_h: float
    systems: list[tuple[int, float]] = field(default_factory=list)  # (page, staff-middle y) per system


def _f(el, tag, default=0.0):
    e = el.find(tag)
    return float(e.text) if e is not None and e.text else default


def parse(path: str, notehead_half_width: float = 5.9) -> Score:
    root = ET.parse(path).getroot()
    d = root.find("defaults")
    page_h = _f(d, "page-layout/page-height")
    page_w = _f(d, "page-layout/page-width")
    margins = d.find("page-layout/page-margins")
    left_m = _f(margins, "left-margin")
    top_m = _f(margins, "top-margin")

    part = root.find("part")
    notes: list[Note] = []
    systems: list[tuple[int, float]] = []
    divisions = 1
    tempo = None
    page = 1
    sys_top = None        # y of the top staff line of the current system, in tenths from the page top
    sys_left = left_m     # x where the current system starts
    measure_x = sys_left  # x where the current measure starts
    onset_q = 0.0         # current measure's start, in quarter notes
    prev_tie_stop = False

    for m in part.findall("measure"):
        width = float(m.get("width", "0"))
        pr = m.find("print")
        if pr is not None or sys_top is None:
            sl = pr.find("system-layout") if pr is not None else None
            new_page = pr is not None and pr.get("new-page") == "yes"
            if new_page:
                page += 1
            sys_margin = _f(sl, "system-margins/left-margin") if sl is not None else 0.0
            if sys_top is None or new_page:
                sys_top = top_m + (_f(sl, "top-system-distance") if sl is not None else 0.0)
            else:
                sys_top = sys_top + STAFF_HEIGHT + (_f(sl, "system-distance") if sl is not None else 0.0)
            sys_left = left_m + sys_margin
            measure_x = sys_left
            systems.append((page, (sys_top + STAFF_HEIGHT / 2) / page_h))

        pos = 0  # divisions into the measure
        longest = 0
        for el in m:
            if el.tag == "attributes":
                dv = el.find("divisions")
                if dv is not None:
                    divisions = int(dv.text)
            elif el.tag == "direction":
                s = el.find("sound")
                if s is not None and s.get("tempo") and tempo is None:
                    tempo = float(s.get("tempo"))
            elif el.tag == "sound" and el.get("tempo") and tempo is None:
                tempo = float(el.get("tempo"))
            elif el.tag == "backup":
                pos -= int(el.find("duration").text)
            elif el.tag == "forward":
                pos += int(el.find("duration").text)
            elif el.tag == "note":
                if el.find("grace") is not None:
                    continue
                dur = int(el.find("duration").text) if el.find("duration") is not None else 0
                if el.find("chord") is not None:
                    continue  # one mark per time step: keep the first note of a chord
                if el.find("voice") is not None and el.find("voice").text not in ("1", None):
                    pos += dur
                    continue
                pitch = el.find("pitch")
                midi = None
                if pitch is not None:
                    midi = (int(pitch.find("octave").text) + 1) * 12 + STEP[pitch.find("step").text] + int(
                        float(pitch.find("alter").text) if pitch.find("alter") is not None else 0)
                ties = [t.get("type") for t in el.findall("tie")]
                dx = float(el.get("default-x", "0"))
                lyr = {ly.get("number", "1"): (ly.findtext("text") or "") for ly in el.findall("lyric")}
                n = Note(
                    index=len(notes), measure=m.get("number"),
                    onset=onset_q + pos / divisions, duration=dur / divisions, midi=midi, page=page,
                    x=(measure_x + dx + notehead_half_width) / page_w,
                    y=(sys_top + STAFF_HEIGHT / 2) / page_h,
                    lyric=lyr.get("1", ""), lyric2=lyr.get("2", ""),
                    tied_from="stop" in ties,
                )
                if n.tied_from and notes and notes[-1].midi == midi:
                    notes[-1].duration += n.duration  # a tied note is one sung note
                else:
                    notes.append(n)
                pos += dur
            longest = max(longest, pos)
        onset_q += longest / divisions
        measure_x += width

    for i, n in enumerate(notes):
        n.index = i
    return Score(notes=notes, pages=page, tempo=tempo or 100.0, page_w=page_w, page_h=page_h, systems=systems)


if __name__ == "__main__":
    import sys
    s = parse(sys.argv[1])
    sung = [n for n in s.notes if n.midi is not None]
    print(f"{len(s.notes)} notes ({len(sung)} sung), {s.pages} pages, {len(s.systems)} systems, tempo {s.tempo}")
    for n in s.notes[:12]:
        print(n)
