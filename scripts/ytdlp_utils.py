"""Atoms around yt-dlp: auto-bootstrap, channel enumeration, per-video fetch.

Single responsibility: everything that talks to yt-dlp. The rest of the
pipeline never calls yt-dlp directly — it goes through here.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

YTDLP = [sys.executable, "-m", "yt_dlp"]

_trusted_hosts = ["--trusted-host", "pypi.org", "--trusted-host", "files.pythonhosted.org"]


def ensure_ytdlp() -> None:
    """Auto-bootstrap: install yt-dlp into the user site if missing.

    On networks with corporate SSL/proxy the first attempt may fail with
    CERTIFICATE_VERIFY_FAILED: retry with --trusted-host in that case.
    """
    try:
        import yt_dlp  # noqa: F401
        return
    except Exception:
        pass
    command = [sys.executable, "-m", "pip", "install", "--user", "-U", "yt-dlp"]
    print("… yt-dlp not found: installing (pip install --user -U yt-dlp)")
    if subprocess.run(command).returncode != 0:
        print("… retrying with --trusted-host (corporate SSL detected)")
        subprocess.run(command + _trusted_hosts, check=True)
    import importlib
    importlib.invalidate_caches()
    import yt_dlp  # noqa: F401


# SSL state: some corporate networks intercept TLS and yt-dlp distrusts the
# CA. On the first CERTIFICATE_VERIFY_FAILED we switch to insecure mode for
# the rest of the session (with a single notice). Single point of control.
_insecure = False
_ssl_hint = "certificate verify failed"


def _run(args: list[str]) -> subprocess.CompletedProcess:
    """The only place that invokes yt-dlp. Auto-falls back to
    --no-check-certificates on an SSL error, then remembers the choice."""
    global _insecure
    extra = ["--no-check-certificates"] if _insecure else []
    result = subprocess.run(YTDLP + extra + args, capture_output=True,
                            text=True, encoding="utf-8", errors="replace")
    if not _insecure and _ssl_hint in (result.stderr or ""):
        _insecure = True
        print("… corporate SSL detected: retrying with --no-check-certificates")
        result = subprocess.run(YTDLP + ["--no-check-certificates"] + args,
                                capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
    return result


def _run_json(args: list[str]) -> list[dict]:
    result = _run(args)
    out: list[dict] = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not out and result.returncode != 0:
        sys.stderr.write(result.stderr[-2000:])
    return out


# Politeness: YouTube sends 429 (Too Many Requests) when hammered. Space out
# requests and retry with backoff. Applied to every download.
_polite = ["--sleep-requests", "0.5", "--retries", "10", "--extractor-retries", "5"]


def normalize_channel(url: str) -> str:
    """Point at the /videos tab so --playlist-end counts videos only.

    @handle, /channel/UC..., /c/..., /user/... -> .../videos
    Playlists (list=) and URLs already on /videos stay unchanged.
    """
    u = url.rstrip("/")
    if "list=" in u or u.endswith(("/videos", "/streams", "/shorts")):
        return u
    if re.search(r"(youtube\.com/(@[^/]+|channel/[^/]+|c/[^/]+|user/[^/]+))$", u):
        return u + "/videos"
    return u


def channel_info(channel_url: str) -> dict:
    """Lightweight channel metadata (title, description, id)."""
    data = _run_json([
        "--flat-playlist", "--playlist-items", "0",
        "--dump-single-json", "--quiet", "--no-warnings", channel_url,
    ])
    return data[0] if data else {}


def list_videos(channel_url: str, limit: int | None = None) -> list[dict]:
    """Returns [{id, title, url, duration, upload_date?}, ...] for the channel."""
    args = ["--flat-playlist", "--dump-json", "--quiet", "--no-warnings"]
    if limit:
        args += ["--playlist-end", str(limit)]
    args.append(normalize_channel(channel_url))
    rows = _run_json(args)
    videos = []
    for r in rows:
        vid = r.get("id")
        if not vid:
            continue
        videos.append({
            "id": vid,
            "title": r.get("title") or vid,
            "url": r.get("url") or f"https://www.youtube.com/watch?v={vid}",
            "duration": r.get("duration"),
            "upload_date": r.get("upload_date"),
        })
    return videos


# SponsorBlock segments to mark in chapters (so distillation can skip them)
_sponsor_categories = "sponsor,selfpromo,intro,outro,interaction"


def _id_from_url(url: str) -> str:
    """Extract the video id from a YouTube URL (watch?v=ID or youtu.be/ID)."""
    found = re.search(r"(?:v=|youtu\.be/|/shorts/)([A-Za-z0-9_-]{11})", url)
    return found.group(1) if found else url.rstrip("/").rsplit("/", 1)[-1]


def fetch_text(video_url: str, folder: Path, video_id: str | None = None,
               langs: str = "en.*,it.*", comments: int | None = None) -> dict:
    """Download subtitles + info json (NO video). Returns paths + metadata.

    Result: {info: dict, sub_path: Path|None, sub_kind: 'manual'|'auto'|None}

    PER-VIDEO ISOLATION: each video works in its own subfolder (folder/<id>)
    and the info.json is read by specific id. Without this, a shared folder
    makes glob('*.info.json')[0] always return the first file alphabetically
    → duplicated transcripts. Also marks SponsorBlock segments so the
    commercial noise can be discarded.
    """
    vid = video_id or _id_from_url(video_url)
    sub_dir = folder / vid
    sub_dir.mkdir(parents=True, exist_ok=True)
    template = str(sub_dir / "%(id)s.%(ext)s")

    # Phase 1: metadata only (no subs). Lightweight, gives us the original
    # language. With comments=N also fetch the top N threads (sorted by
    # relevance, with a few replies to capture the creator's answers).
    phase1_args = _polite + [
        "--skip-download", "--write-info-json",
        "--sponsorblock-mark", _sponsor_categories,
        "--quiet", "--no-warnings", "-o", template,
    ]
    if comments:
        phase1_args += [
            "--write-comments", "--extractor-args",
            f"youtube:comment_sort=top;max_comments={comments * 2},{comments},5,2",
        ]
    _run(phase1_args + [video_url])
    info = {}
    info_path = sub_dir / f"{vid}.info.json"
    if not info_path.exists():
        candidates = list(sub_dir.glob("*.info.json"))
        info_path = candidates[0] if candidates else info_path
    if info_path.exists():
        try:
            info = json.loads(info_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            info = {}
    info.setdefault("id", vid)

    # Phase 2: download ONLY the original language (no translations → fewer
    # 429s, higher fidelity). If the original is unknown, fall back to the
    # requested languages.
    orig = (info.get("language") or "").split("-")[0].lower()
    wanted = f"{orig}.*,{orig}-orig" if orig else langs
    _run(_polite + [
        "--skip-download", "--write-subs", "--write-auto-subs",
        "--sub-langs", wanted, "--sub-format", "vtt/best",
        "--sleep-subtitles", "1", "--quiet", "--no-warnings",
        "-o", template, video_url,
    ])

    subtitles = sorted(sub_dir.glob(f"{vid}*.vtt")) + sorted(sub_dir.glob(f"{vid}*.srt"))
    sub_path = _pick_subtitle(subtitles, info)
    sub_kind = None
    if sub_path:
        manual_langs = set((info.get("subtitles") or {}).keys())
        sub_kind = "manual" if _lang_of(sub_path, vid) in manual_langs else "auto"
    return {"info": info, "sub_path": sub_path, "sub_kind": sub_kind}


def _lang_of(sub: Path, vid: str) -> str:
    """Extract the language code from <id>.<lang>.<ext>."""
    rest = sub.name[len(vid) + 1:]
    return rest.rsplit(".", 1)[0]


def _pick_subtitle(subtitles: list[Path], info: dict) -> Path | None:
    """Prefer the video's ORIGINAL track ('-orig') over translations."""
    if not subtitles:
        return None
    vid = info.get("id", "")
    orig = (info.get("language") or "").split("-")[0].lower()
    by_lang = {_lang_of(p, vid).lower(): p for p in subtitles}
    for lang, p in by_lang.items():              # 1) track marked as original
        if lang.endswith("-orig"):
            return p
    if orig:                                      # 2) match the original language
        for lang, p in by_lang.items():
            if lang.startswith(orig):
                return p
    return subtitles[0]                           # 3) fallback


def fetch_audio(video_url: str, folder: Path, video_id: str | None = None) -> Path | None:
    """Download bestaudio as mp3 for whisper (per-video isolated). Returns mp3."""
    vid = video_id or _id_from_url(video_url)
    sub_dir = folder / vid
    sub_dir.mkdir(parents=True, exist_ok=True)
    template = str(sub_dir / "%(id)s.%(ext)s")
    _run(_polite + [
        "-f", "bestaudio/best", "-x", "--audio-format", "mp3",
        "--quiet", "--no-warnings", "-o", template, video_url,
    ])
    mp3 = sorted(sub_dir.glob("*.mp3"))
    return mp3[0] if mp3 else None
