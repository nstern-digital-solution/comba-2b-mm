"""Parse the corpus's cleaned-text-with-inline-media-markers format.

Doc body is UTF-8 text with markers at the media's position:
    [IMG:<64hex>]  [AUDIO:<64hex>]  [VIDEO:<64hex>]
Markers have no guaranteed surrounding whitespace. Raw placeholders
(__IMG_n__ / __AUDIO_n__ / __VID_n__) shouldn't be stored but are stripped
defensively. Trailing audio/video markers = present but position-unknown.
"""
from __future__ import annotations

import glob
import os
import re

MARKER = re.compile(r"\[(IMG|AUDIO|VIDEO):([0-9a-f]{64})\]")
_PLACEHOLDER = re.compile(r"__(?:IMG|AUDIO|VID)_\d+__")

_KIND = {"IMG": "image", "AUDIO": "audio", "VIDEO": "video"}


def segments(doc_text: str):
    """-> ordered list of ('text', str) and ('image'|'audio'|'video', sha).
    Text runs are placeholder-stripped; empty text runs are dropped."""
    out, last = [], 0
    for m in MARKER.finditer(doc_text):
        if m.start() > last:
            t = _PLACEHOLDER.sub("", doc_text[last:m.start()])
            if t:
                out.append(("text", t))
        out.append((_KIND[m.group(1)], m.group(2)))
        last = m.end()
    if last < len(doc_text):
        t = _PLACEHOLDER.sub("", doc_text[last:])
        if t:
            out.append(("text", t))
    return out


def strip_markers(doc_text: str) -> str:
    """Text-only view (for counting text tokens)."""
    return _PLACEHOLDER.sub("", MARKER.sub("", doc_text))


def resolve_local(media_dir: str, sha: str):
    """media_dir/<sha[:2]>/<sha>.* -> full path, or None. Extension unknown in
    the marker, so glob it."""
    hits = glob.glob(os.path.join(media_dir, sha[:2], sha + ".*"))
    return hits[0] if hits else None
