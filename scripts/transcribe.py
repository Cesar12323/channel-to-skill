"""Atom: audio file -> transcript via faster-whisper (local, offline).

Single responsibility: speech to text. faster-whisper is imported lazily so
the rest of the pipeline runs even when whisper is not needed. The model is
cached at module level, so a batch of videos reuses a single load.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console  # noqa: E402
console.setup()
import srt_clean  # noqa: E402

_model = None
_model_name = None


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


def _get_model(size: str = "small"):
    global _model, _model_name
    if _model is not None and _model_name == size:
        return _model
    from faster_whisper import WhisperModel
    # int8 on CPU is the best trade-off for batch transcription on a laptop.
    _model = WhisperModel(size, device="cpu", compute_type="int8")
    _model_name = size
    return _model


def transcribe(audio_path: str | Path, size: str = "small",
               language: str | None = None) -> dict:
    """Returns {'text': str, 'cues': [(second, text)], 'language': str}."""
    model = _get_model(size)
    segments, info = model.transcribe(
        str(audio_path), language=language, vad_filter=True,
        beam_size=5, condition_on_previous_text=False,
    )
    cue_list: list[tuple[float, str]] = []
    pieces: list[str] = []
    for seg in segments:
        t = seg.text.strip()
        if t:
            cue_list.append((float(seg.start), t))
            pieces.append(t)
    return {
        "text": " ".join(pieces).strip(),
        "cues": cue_list,
        "language": getattr(info, "language", language) or "",
    }


def timed_markdown(cue_list: list[tuple[float, str]], every: int = 60) -> str:
    """Delegates to the single formatter in srt_clean: same [mm:ss] signature."""
    return srt_clean.markdown_from_cues(cue_list, every)


if __name__ == "__main__":
    import sys
    print(transcribe(sys.argv[1])["text"])
