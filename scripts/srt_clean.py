"""Atom: subtitle file (SRT/VTT) -> clean text with time markers.

Single responsibility: turn a subtitle file into (a) readable prose and
(b) a list of (seconds, text) cues for citability. YouTube auto-subs repeat
lines while scrolling, so de-duplication happens at line level.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

_re_time = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[.,](\d{1,3})\s*-->\s*"
    r"(\d{1,2}):(\d{2}):(\d{2})[.,](\d{1,3})"
)
_re_tag = re.compile(r"<[^>]+>")          # inline vtt tags like <c> or <00:00:01.000>
_re_number_only = re.compile(r"^\d+$")     # srt cue index lines

# Non-speech caption annotations: [Music], [laughter], [snorts], [applause],
# and YouTube's censored-profanity marker, which arrives as [&nbsp;__&nbsp;].
# Bounded to 40 chars so a genuine spoken aside in brackets survives.
_re_annotation = re.compile(r"\[[^\]]{0,40}\]")
_re_speaker = re.compile(r">>+")           # speaker-change marker, as &gt;&gt;


def strip_caption_noise(text: str) -> str:
    """Removes what the CAPTIONER wrote, keeping what the SPEAKER said.

    Auto-subs carry HTML entities and non-speech annotations. Left in, they are
    not just ugly: they are frequent and evenly spread, so they score as real
    domain signal — "music" ranked second in signals.md and [laughter]/[snorts]/
    [clears throat] formed an entire community of the MindGraph. Noise that
    repeats looks exactly like a topic to every downstream count."""
    text = html.unescape(text)             # &gt;&gt; -> >>, &nbsp; -> \xa0
    text = text.replace("\xa0", " ")
    text = _re_annotation.sub(" ", text)
    # Speaker changes carry real information in interviews: keep them as the
    # conventional dash instead of dropping them.
    text = _re_speaker.sub(" — ", text)
    return text


def _to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000.0


def cues(path: str | Path) -> list[tuple[float, str]]:
    """Returns [(start_second, text_line), ...] de-duplicated per LINE.

    YouTube auto-subs scroll: each cue repeats the visible lines of the
    previous cue while adding a new one. De-dup must happen per line, not per
    cue, otherwise the text comes out roughly doubled.
    """
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    out: list[tuple[float, str]] = []
    start: float | None = None
    last = ""

    for line in raw.splitlines():
        line = line.strip()
        if not line or line == "WEBVTT" or line.startswith(("Kind:", "Language:")):
            continue
        found = _re_time.match(line)
        if found:
            start = _to_seconds(*found.groups()[:4])
            continue
        if _re_number_only.match(line) and start is None:
            continue  # srt index line
        text = _re_tag.sub("", line)
        text = strip_caption_noise(text)
        text = re.sub(r"\s+", " ", text).strip()
        # A line that was ONLY an annotation ("[Music]") is now empty: drop it,
        # and do not let it become `last` or the scroll-dedup loses its anchor.
        if not text or text == "—" or text == last:
            continue
        # line that merely extends the previous one (scrolling): replace it
        if last and text.startswith(last):
            out[-1] = (out[-1][0], text)
        else:
            out.append((start if start is not None else 0.0, text))
        last = text
    return out


def plain_text(path: str | Path) -> str:
    """Readable transcript without time markers."""
    return "\n".join(t for _, t in cues(path)).strip()


def markdown_from_cues(cue_list: list[tuple[float, str]], every: int = 60) -> str:
    """Cues (second, text) -> prose with a [mm:ss] marker roughly every
    `every` seconds. Single formatter for subtitles AND whisper (transcribe.py
    delegates here: same time signature everywhere)."""
    lines: list[str] = []
    next_mark = 0.0
    for at, text in cue_list:
        if at >= next_mark:
            mm, ss = divmod(int(at), 60)
            lines.append(f"\n**[{mm:02d}:{ss:02d}]** {text}")
            next_mark = at + every
        else:
            lines.append(text)
    return " ".join(l.strip() for l in lines).replace("  ", " ").strip()


def timed_markdown(path: str | Path, every: int = 60) -> str:
    """Transcript with a [mm:ss] marker roughly every `every` seconds."""
    return markdown_from_cues(cues(path), every)


if __name__ == "__main__":
    import sys
    print(plain_text(sys.argv[1]))
