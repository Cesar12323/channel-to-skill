"""Atom: sources/ + meta.json -> index.json (topic → video+timestamp map).

Single responsibility: make the skill QUERYABLE. Aggregates each video's
chapters (title + timestamp) into a flat, sortable index, so the agent can
answer "where does he talk about X?" citing video + [mm:ss] without re-reading
the whole corpus. Deterministic: no semantics, extraction only.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console  # noqa: E402
console.setup()
import source_md  # noqa: E402

_re_frontmatter = re.compile(r"^(\w+):\s*(.*)$")
_re_chapter = re.compile(r"^-\s*\[(\d{1,3}:\d{2})\]\s*(.+)$")  # "- [mm:ss] Title"
_re_time_marker = re.compile(r"\*\*\[(\d{1,3}:\d{2})\]\*\*")
_re_chapters_heading = re.compile(r"^##\s+(Chapters|Capitoli)\s*$")


def _synthetic_chapters(text: str, every_sec: int = 180, words: int = 7) -> list[dict]:
    """Videos WITHOUT chapters: generate pseudo-chapters from the [mm:ss]
    markers of the transcript, one every ~every_sec, titled with the first
    words of the block. So index.json covers the whole corpus, not just the
    well-curated videos."""
    body = source_md.transcript_body(text)
    if not body:
        return []
    markers = list(_re_time_marker.finditer(body))
    out: list[dict] = []
    next_at = 0
    for i, m in enumerate(markers):
        mm, ss = m.group(1).split(":")
        seconds = int(mm) * 60 + int(ss)
        if seconds < next_at:
            continue
        end = markers[i + 1].start() if i + 1 < len(markers) else len(body)
        block = body[m.end():end].strip()
        title = " ".join(block.split()[:words])
        if not title:
            continue
        out.append({"time": m.group(1), "title": title + "…", "synthetic": True})
        next_at = seconds + every_sec
    return out


def _read_source(path: Path) -> dict:
    """Extracts minimal frontmatter + chapters from a source file. If the
    video has no chapters of its own, synthesizes them from the transcript."""
    text = path.read_text(encoding="utf-8", errors="replace")
    header: dict[str, str] = {}
    if text.startswith("---"):
        block = text.split("---", 2)[1]
        for line in block.splitlines():
            found = _re_frontmatter.match(line.strip())
            if found:
                header[found.group(1)] = found.group(2).strip().strip('"')
    chapters = []
    inside = False
    for line in text.splitlines():
        s = line.strip()
        if _re_chapters_heading.match(s):
            inside = True
            continue
        if inside and s.startswith("## "):
            break
        if inside:
            found = _re_chapter.match(s)
            if found:
                chapters.append({"time": found.group(1), "title": found.group(2).strip(),
                                 "synthetic": False})
    if not chapters:
        chapters = _synthetic_chapters(text)
    return {"header": header, "chapters": chapters}


def _url_at_time(url: str, mmss: str) -> str:
    """Appends &t= to a YouTube URL to deep-link the timestamp."""
    parts = mmss.split(":")
    seconds = int(parts[0]) * 60 + int(parts[1])
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}t={seconds}s"


def build(root: str | Path) -> dict:
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    videos_out = []
    flat = []
    for v in meta.get("videos", []):
        source = root / Path(v["file"])
        if not source.exists():
            continue
        parsed = _read_source(source)
        url = v.get("url") or parsed["header"].get("url", "")
        chapters = parsed["chapters"]
        videos_out.append({
            "n": v["n"], "id": v["id"], "title": v["title"], "url": url,
            "date": v.get("date"), "chapters": chapters,
        })
        for ch in chapters:
            flat.append({
                "video_n": v["n"], "video_title": v["title"],
                "time": ch["time"], "topic": ch["title"],
                "link": _url_at_time(url, ch["time"]),
                "synthetic": bool(ch.get("synthetic")),
            })
    index = {
        "channel": meta.get("channel"),
        "channel_url": meta.get("channel_url"),
        "video_count": len(videos_out),
        "chapter_count": len(flat),
        "videos": videos_out,
        "chapter_index": flat,
    }
    (root / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return index


if __name__ == "__main__":
    ix = build(sys.argv[1])
    print(f"index.json: {ix['video_count']} videos, {ix['chapter_count']} chapters indexed")
