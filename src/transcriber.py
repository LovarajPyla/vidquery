"""YouTube transcript extraction and time-based chunking.

Compatible with current and older versions of youtube-transcript-api.

Expected by app.py:
    from src.transcriber import get_chunked_transcript, extract_video_id

Install:
    pip install -U youtube-transcript-api
"""

from __future__ import annotations

import re
from typing import Any, Iterable
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi


_VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_video_id(url: str) -> str:
    """Extract an 11-character YouTube video ID from common URL formats."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please enter a YouTube video URL.")

    value = url.strip()
    if _VIDEO_ID_PATTERN.fullmatch(value):
        return value

    # Accept URLs pasted without a scheme, e.g. www.youtube.com/watch?v=...
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        value = "https://" + value.lstrip("/")

    parsed = urlparse(value)
    host = (parsed.hostname or "").lower()
    video_id = None

    if host in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/")[0]
    elif host.endswith("youtube.com") or host.endswith("youtube-nocookie.com"):
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            parts = [part for part in parsed.path.split("/") if part]
            if len(parts) >= 2 and parts[0] in {
                "shorts", "embed", "live", "v"
            }:
                video_id = parts[1]

    if video_id and _VIDEO_ID_PATTERN.fullmatch(video_id):
        return video_id

    raise ValueError(
        "Invalid YouTube URL. Use a standard video, Shorts, or youtu.be link."
    )


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS or MM:SS."""
    total = max(0, int(float(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _snippet_value(snippet: Any, key: str, default: Any = None) -> Any:
    """Read a transcript snippet from either dict or object API results."""
    if isinstance(snippet, dict):
        return snippet.get(key, default)
    return getattr(snippet, key, default)


def _to_entries(transcript_data: Iterable[Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []

    for snippet in transcript_data:
        raw_text = _snippet_value(snippet, "text", "")
        text = str(raw_text or "").replace("\n", " ").strip()
        if not text:
            continue

        raw_start = _snippet_value(snippet, "start", 0.0)
        try:
            start = float(raw_start or 0.0)
        except (TypeError, ValueError):
            start = 0.0

        entries.append({"text": text, "start": start})

    entries.sort(key=lambda item: item["start"])
    return entries


def fetch_subtitles(video_id: str) -> list[dict[str, Any]]:
    """Fetch transcript snippets, preferring English when available.

    Supports the instance-based API used by recent releases and the legacy
    get_transcript API. Returns normalized dictionaries with text/start keys.
    """
    api = YouTubeTranscriptApi()
    errors: list[str] = []

    # Recent youtube-transcript-api versions expose api.list(video_id).
    list_method = getattr(api, "list", None)
    if callable(list_method):
        try:
            transcript_list = list_method(video_id)
            try:
                transcript = transcript_list.find_transcript(
                    ["en", "en-US", "en-GB"]
                )
            except Exception:
                # Use the first available transcript if English is unavailable.
                transcript = next(iter(transcript_list))

            fetched = transcript.fetch()
            entries = _to_entries(fetched)
            if entries:
                return entries
        except Exception as exc:
            errors.append(str(exc))

    # Current API also exposes api.fetch(video_id, languages=[...]).
    fetch_method = getattr(api, "fetch", None)
    if callable(fetch_method):
        try:
            try:
                fetched = fetch_method(
                    video_id,
                    languages=["en", "en-US", "en-GB"]
                )
            except TypeError:
                fetched = fetch_method(video_id)

            entries = _to_entries(fetched)
            if entries:
                return entries
        except Exception as exc:
            errors.append(str(exc))

    # Older releases used the class-level get_transcript method.
    legacy_method = getattr(YouTubeTranscriptApi, "get_transcript", None)
    if callable(legacy_method):
        try:
            fetched = legacy_method(
                video_id,
                languages=["en", "en-US", "en-GB"]
            )
            entries = _to_entries(fetched)
            if entries:
                return entries
        except Exception as exc:
            errors.append(str(exc))

    detail = errors[-1] if errors else "No transcript was returned."
    raise RuntimeError(
        "Could not fetch the YouTube transcript. The video may have captions "
        "disabled, be unavailable, or block transcript access. "
        f"Details: {detail}"
    )


def get_chunked_transcript(
    video_url: str,
    window_seconds: int = 60
) -> list[dict[str, Any]]:
    """Fetch a video's transcript and group it into time-window chunks.

    Each returned item has: chunk_id, timestamp, and text.
    These fields match the metadata expected by vector_store.index_video_chunks.
    """
    if not isinstance(window_seconds, int) or window_seconds <= 0:
        raise ValueError("window_seconds must be a positive integer.")

    video_id = extract_video_id(video_url)
    entries = fetch_subtitles(video_id)

    if not entries:
        raise RuntimeError("No subtitles found for this video.")

    chunks: list[dict[str, Any]] = []
    current_texts: list[str] = []
    chunk_start = entries[0]["start"]

    for item in entries:
        if (
            current_texts
            and item["start"] - chunk_start >= window_seconds
        ):
            chunks.append({
                "chunk_id": f"chunk_{len(chunks)}",
                "timestamp": format_timestamp(chunk_start),
                "text": " ".join(current_texts),
            })
            current_texts = []
            chunk_start = item["start"]

        current_texts.append(item["text"])

    if current_texts:
        chunks.append({
            "chunk_id": f"chunk_{len(chunks)}",
            "timestamp": format_timestamp(chunk_start),
            "text": " ".join(current_texts),
        })

    return chunks


if __name__ == "__main__":
    test_url = input("Enter YouTube URL: ").strip()
    try:
        transcript_chunks = get_chunked_transcript(test_url)
        print(f"Extracted {len(transcript_chunks)} transcript chunks.")
        for chunk in transcript_chunks[:3]:
            print(f"\n[{chunk['timestamp']}] {chunk['text']}")
    except Exception as exc:
        print(f"Transcript error: {exc}")
