"""Versioned serialization for trusted, post-OCR packet evidence.

The expensive part of this pipeline is turning a PDF into trusted page text and
word boxes. Extraction and adjudication are cheap. This module stores only the
post-trust-boundary :class:`Packet` representation so extractor and policy
experiments can replay the exact same evidence without rerunning OCR.

The cache is a development artifact, not part of a prediction and not a source
of truth. Runtime PDFs remain authoritative; a cache record is accepted only
when its schema version is understood.
"""

from __future__ import annotations

from .ingest import Packet, Page, Word

CACHE_SCHEMA_VERSION = 1


def packet_to_record(packet: Packet) -> dict:
    """Return a JSON-serializable record containing trusted packet evidence."""
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "case_id": packet.case_id,
        "path": packet.path,
        "error": packet.error,
        "pages": [
            {
                "number": page.number,
                "text": page.text,
                "words": [
                    {
                        "text": word.text,
                        "x0": word.x0,
                        "top": word.top,
                        "x1": word.x1,
                        "bottom": word.bottom,
                    }
                    for word in page.words
                ],
                "quarantined": page.quarantined,
                "reasons": list(page.reasons),
                "char_count": page.char_count,
                "visible_alnum": page.visible_alnum,
                "needs_ocr": page.needs_ocr,
                "image_count": page.image_count,
            }
            for page in packet.pages
        ],
    }


def packet_from_record(record: dict) -> Packet:
    """Reconstruct a :class:`Packet` from one versioned cache record."""
    version = record.get("schema_version")
    if version != CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported evidence-cache schema {version!r}; "
            f"expected {CACHE_SCHEMA_VERSION}"
        )
    case_id = str(record.get("case_id", "")).strip()
    if not case_id:
        raise ValueError("evidence-cache record is missing case_id")

    pages: list[Page] = []
    for raw_page in record.get("pages", []):
        words = [
            Word(
                text=str(raw_word.get("text", "")),
                x0=float(raw_word.get("x0", 0.0)),
                top=float(raw_word.get("top", 0.0)),
                x1=float(raw_word.get("x1", 0.0)),
                bottom=float(raw_word.get("bottom", 0.0)),
            )
            for raw_word in raw_page.get("words", [])
        ]
        pages.append(
            Page(
                number=int(raw_page.get("number", len(pages) + 1)),
                text=str(raw_page.get("text", "")),
                words=words,
                quarantined=str(raw_page.get("quarantined", "")),
                reasons=[str(x) for x in raw_page.get("reasons", [])],
                char_count=int(raw_page.get("char_count", 0)),
                visible_alnum=int(raw_page.get("visible_alnum", 0)),
                needs_ocr=bool(raw_page.get("needs_ocr", False)),
                image_count=int(raw_page.get("image_count", 0)),
            )
        )

    return Packet(
        case_id=case_id,
        path=str(record.get("path", "")),
        pages=pages,
        error=str(record.get("error", "")),
    )
