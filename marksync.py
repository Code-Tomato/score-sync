"""Read and write Mark Sync files: the .marksync backup bundle and the plain marks JSON."""
from __future__ import annotations

import json
import re


def read_backup(path: str) -> dict:
    """A .marksync backup is 'MARKSYNC-BACKUP 1\\n<json length>\\n<json><file bytes...>'."""
    with open(path, "rb") as fh:
        data = fh.read()
    magic, length, rest = data.split(b"\n", 2)
    if not magic.startswith(b"MARKSYNC-BACKUP"):
        raise ValueError(f"{path}: not a Mark Sync backup")
    n = int(length)
    return json.loads(rest[:n])


def tracks_from(path: str) -> dict[str, list[list[float]]]:
    """Every track's points, by track name, from a backup or a marks JSON."""
    with open(path, "rb") as fh:
        head = fh.read(16)
    if head.startswith(b"MARKSYNC-BACKUP"):
        doc = read_backup(path)
        return {t["name"]: t["points"] for p in doc["projects"] for t in p["tracks"]}
    with open(path) as fh:
        doc = json.load(fh)
    return {t["name"]: t["points"] for t in doc["tracks"]}


def write_marks(path: str, *, name: str, pdf: str, pages: int, tracks: list[dict], folders=None) -> None:
    doc = {
        "app": "mark-sync",
        "version": 2,
        "name": name,
        "pdf": pdf,
        "pages": pages,
        "folders": folders or [],
        "tracks": tracks,
    }
    # one point per line keeps the file readable and diffable
    body = json.dumps(doc, ensure_ascii=False, indent=2)
    body = re.sub(r"\[\s+([-\d.]+),\s+(\d+),\s+([-\d.]+),\s+([-\d.]+)\s+\]", r"[\1, \2, \3, \4]", body)
    with open(path, "w") as fh:
        fh.write(body + "\n")


def write_backup(path: str, *, project_id: str, name: str, pdf_path: str, pdf_name: str, pages: int,
                 tracks: list[dict], folders=None) -> None:
    """A .marksync backup that Mark Sync's My Hymns can import: one project, its PDF, and one audio file per
    track. tracks: [{"name", "audio_path", "points"}]. Layout: 'MARKSYNC-BACKUP 1', the JSON's byte length,
    the JSON, then the files back to back at the offsets the JSON lists."""
    import os
    import uuid
    import mimetypes
    blobs = [open(pdf_path, "rb").read()]
    files = []
    proj_tracks = []
    for t in tracks:
        blobs.append(open(t["audio_path"], "rb").read())
        fname = os.path.basename(t["audio_path"])
        mime = "audio/mp4" if fname.lower().endswith((".m4a", ".mp4")) else (mimetypes.guess_type(fname)[0] or "audio/mpeg")
        proj_tracks.append({
            "id": str(uuid.uuid4()), "name": t["name"], "fileName": fname, "startAt": None,
            "points": t["points"],
            "audio": {"file": len(blobs) - 1, "name": fname, "type": mime},
        })
    off = 0
    for b in blobs:
        files.append({"offset": off, "length": len(b)})
        off += len(b)
    doc = {
        "app": "mark-sync", "kind": "backup", "version": 1, "files": files,
        "projects": [{
            "id": project_id, "name": name, "folders": folders or [], "pdfName": pdf_name, "pages": pages,
            "pdf": {"file": 0, "name": pdf_name, "type": "application/pdf"},
            "cursorSize": 0.05, "glideToLineEnd": True,
            "tracks": proj_tracks,
        }],
    }
    body = json.dumps(doc, ensure_ascii=False).encode()
    with open(path, "wb") as fh:
        fh.write(b"MARKSYNC-BACKUP 1\n" + str(len(body)).encode() + b"\n" + body)
        for b in blobs:
            fh.write(b)
