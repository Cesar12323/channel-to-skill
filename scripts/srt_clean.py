"""Subtitle file (SRT/VTT) to clean text with time markers.

Turns a subtitle file into readable prose and into a list of (seconds, text)
cues for citability. That is the whole job.

YouTube auto-subs repeat lines while scrolling. De-duplication therefore
happens at line level.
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

# Non-speech caption annotations such as [Music], [laughter], [snorts] and
# [applause]. YouTube's censored-profanity marker also lands here, arriving
# as [&nbsp;__&nbsp;]. Bounded to 40 chars so a genuine spoken aside in
# brackets survives.
_re_annotation = re.compile(r"\[[^\]]{0,40}\]")
_re_speaker = re.compile(r">>+")           # speaker-change marker, as &gt;&gt;


def strip_caption_noise(text: str) -> str:
    """Removes what the captioner wrote and keeps what the speaker said.

    Auto-subs carry HTML entities and non-speech annotations. Leaving them in
    is not just ugly. They are frequent and evenly spread, so every downstream
    count reads them as real domain signal. In one run "music" ranked second
    in signals.md, and [laughter], [snorts] and [clears throat] formed a whole
    community of their own in the MindGraph. Noise that repeats looks exactly
    like a topic.
    """
    text = html.unescape(text)             # &gt;&gt; -> >>, &nbsp; -> \xa0
    text = text.replace("\xa0", " ")
    text = _re_annotation.sub(" ", text)
    # Speaker changes carry real information in interviews. Keep them as the
    # conventional dash instead of dropping them.
    text = _re_speaker.sub(" — ", text)
    return text


def _to_seconds(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000.0


def cues(path: str | Path) -> list[tuple[float, str]]:
    """Returns [(start_second, text_line), ...] de-duplicated per line.

    YouTube auto-subs scroll. Each cue repeats the visible lines of the
    previous cue and adds a new one. De-duplication must therefore happen per
    line rather than per cue, otherwise the text comes out roughly doubled.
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
        # A line that was only an annotation like "[Music]" is now empty.
        # Drop it, and do not let it become `last`, or the scroll-dedup
        # loses its anchor.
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
    """Cues (second, text) to prose with a [mm:ss] marker roughly every
    `every` seconds.

    This is the single formatter for both subtitles and whisper. transcribe.py
    delegates here so the time signature stays the same everywhere.
    """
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
