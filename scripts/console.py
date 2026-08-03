"""Atom: make stdout/stderr safe for the text this skill actually prints.

Single responsibility: every entry point of this skill prints video titles,
quotes and progress glyphs (·, →, ✓, …). On Windows the default console
encoding is cp1252, so any of those raises UnicodeEncodeError and kills the
run — or, worse, silently mangles accented titles into '?'. A channel in
Italian, Spanish or French would come out of search.py corrupted.

Line buffering is part of the same concern: without it Python fully buffers
when stdout is not a tty, so a long run piped to a log shows nothing until it
finishes and looks hung.

Usage — first thing in any module with a __main__:
    import console; console.setup()
"""
from __future__ import annotations

import sys


def setup() -> None:
    """Idempotent, never raises: a console fix must not be able to break a run."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace",
                               line_buffering=True)
        except (AttributeError, ValueError):
            # Python < 3.7, or a stream replaced by a non-TextIOWrapper
            # (pytest capture, some CI runners). Printing still works; only
            # exotic glyphs may degrade.
            pass
