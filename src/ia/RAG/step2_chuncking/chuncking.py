"""Step 2 - Chunking: splits the documents into passages, one article at a time."""

import hashlib
import json
import re
import subprocess
import unicodedata
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from ia.RAG.step1_ingestion.extract import (
    SupportedExtensions,
    read_pages,
    strip_repeated_edges,
)

# Latin suffixes of inserted articles ("Art. 5bis", "Art. 12ter").
SUFFIXES = r"bis|ter|quater|quinquies|sexies|septies|octies|novies|decies"
# Regex pattern to match article numbers in legal documents, including optional suffixes and ranges
Articles = re.compile(
    r"(?im)^[ \t]*(?:art(?:ikel|icle)?\.?)[ \t]+"
    rf"(?P<num>\d+(?:er|re)?(?:/\d+)*(?:[ \t]*-[ \t]*\d+(?:/\d+)*)?(?:[ \t]*(?:{SUFFIXES})\b)?|premier\b|unique\b)"
    r"(?=[ \t]*(?:[.:]|$)|[ \t]+(?-i:[§(\[<«A-ZÀ-Ý]))"
)
# Structural lines without content: chapter and section titles, table of contents entries.
STRUCTURAL = re.compile(
    r"(?i)^[\s.:–-]*(?:(?:titre|chapitre|section|sous-section|livre|partie|titel|hoofdstuk|"
    r"afdeling|onderafdeling|table des matières|inhoud\w*)\b.*|\(\s*\.\.\.\s*-\s*\.\.\.\s*\)|[ivxlc\d]+\.?)?\s*$"
)
# Preferred cuts, in order: before a "§ 2." paragraph, then blank line, sentence, line, space.
CUT_PATTERNS = tuple(
    re.compile(pattern) for pattern in (r"\n(?=[ \t]*§[ \t]*\d)", r"\n\s*\n", r"[.!?]\s+", r"\n", r"\s+")
)
@dataclass(frozen=True)
class Chunk:
    """A chunk of text extracted from a document."""
    id: str  # hash of source + position + text: changes only if the text changes
    source: str  # file path, relative to the document folder
    page: int | None  # first page of the passage (None for TXT/MD files)
    text: str  # the passage itself
    chunk_id: str | None = None  # readable id, e.g. "cct38_art_11_1" (needs metadata.json)
    source_id: str | None = None  # short name of the document, from metadata.json
    article: str | None = None  # article number, if the passage belongs to an article
    version_date: str | None = None  # date of the version of the text, from metadata.json
    langue: str | None = None  # language of the document, from metadata.json
    page_fin: int | None = None  # last page, only when the passage spans several pages
    titre: str | None = None  # title of the document, from metadata.json



def readable_chunk_id(
    source_id: str, article: str | None, version_date: str | None, page: int | None, number: int
) -> str:
    """Human-readable id: by article ("src_art_11_v20240101_1") or else by page ("src_p5_2")."""
    if article:
        slug = re.sub(r"[^0-9a-z]+", "_", article.lower()).strip("_")
        version = f"_v{version_date.replace('-', '')}" if version_date else ""
        return f"{source_id}_art_{slug}{version}_{number}"
    return f"{source_id}_p{page}_{number}" if page is not None else f"{source_id}_{number}"


def article_number(raw: str) -> str:
    """Converts a raw article number string to a standardized format."""
    # "1er", "1re", "premier" -> "1"; spaces removed ("5 bis" -> "5bis").
    number = re.sub(r"\s+", "", raw.lower())
    if number == "premier":
        return "1"
    return re.sub(r"(\d+)(er|re)?", r"\1", number)


def article_sections(text: str) -> list[tuple[int, int, str | None]]:
    """Splits the text into (start, end, article) sections. The section before the first article,
    and table of contents entries ("Art. 2-12", "Art. 5" followed by a title), have no article."""
    # Find all article candidates in the text using the Articles regex pattern.
    candidates = list(Articles.finditer(text))
    heads: list[tuple[int, str]] = []
    for i, match in enumerate(candidates):
        number = article_number(match["num"])
        # First non-empty line after the heading, up to the next candidate.
        end = candidates[i + 1].start() if i + 1 < len(candidates) else len(text)
        first = next((line for line in text[match.end():end].splitlines() if line.strip(" \t.")), "")
        # Skip candidates that are likely part of a table of contents or structural lines, such as those containing a dash or matching the STRUCTURAL pattern.
        if "-" in number or STRUCTURAL.match(first.strip(" \t.")):
            continue
        heads.append((match.start(), number))
    # Create sections based on the identified article heads, including the section before the first article.
    sections = []
    starts = [0, *(start for start, _ in heads), len(text)]
    articles = [None, *(number for _, number in heads)]
    for (left, right), article in zip(pairwise(starts), articles):
        if text[left:right].strip():
            sections.append((left, right, article))
    return sections


def _windows(text: str, left: int, right: int, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    """(start, end) windows of at most size characters in text[left:right], with natural cuts."""
    start = left
    while start < right:
        end = min(start + size, right)
        if end < right:
            # Looks for a cut in the second half and makes sure the window moves on despite the overlap.
            minimum = start + max(size // 2, overlap + 1)
            # Prefers a paragraph, then a sentence, a line or a space.
            for pattern in CUT_PATTERNS:
                cut_end = max((cut.end() for cut in pattern.finditer(text, minimum, end)), default=0)
                if cut_end:
                    end = cut_end
                    break
        yield start, end
        if end == right:
            break
        # Repeats the last characters of the previous window.
        start = end - overlap


def split_spans(text: str, size: int, overlap: int) -> Iterator[tuple[int, int, str | None, str]]:
    """(start, end, article, text) passages: never spanning two articles."""
    if not 0 <= overlap < size:
        raise ValueError("Chunk settings must satisfy 0 <= overlap < size.")
    for left, right, article in article_sections(text):
        # Skips whitespace at section edges so that positions point at text.
        # (left is updated first, so right is computed on the already trimmed slice.)
        left += len(text[left:right]) - len(text[left:right].lstrip())
        right -= len(text[left:right]) - len(text[left:right].rstrip())
        for start, end in _windows(text, left, right, size, overlap):
            if chunk := text[start:end].strip():
                yield start, end, article, chunk


# Produces passages of at most size characters.
# overlap sets how much windows overlap within a section.
def split_text(text: str, size: int, overlap: int) -> Iterator[str]:
    """Keeps short sections whole and favours natural cuts."""
    for _, _, _, chunk in split_spans(text, size, overlap):
        yield chunk


# Optional table in the document folder: source_id, title, language and date of each file.
METADATA_FILE = "metadata.json"


@dataclass(frozen=True)
class DocumentMetadata:
    """Metadata of one document, read from metadata.json."""
    source_id: str
    titre: str | None = None
    langue: str | None = None
    version_date: str | None = None


def table_key(name: str) -> str:
    """Normalises a file name so that accents match whatever the file system does."""
    return unicodedata.normalize("NFC", name)


def load_metadata(root: Path) -> dict[str, DocumentMetadata] | None:
    """Reads root/metadata.json. Returns None if the corpus has no table."""
    file = root / METADATA_FILE
    if not file.is_file():
        return None
    # utf-8-sig also accepts a file saved with a BOM (e.g. by Windows Notepad).
    documents = json.loads(file.read_text(encoding="utf-8-sig")).get("documents", {})
    return {
        table_key(name): DocumentMetadata(
            source_id=entry["source_id"], titre=entry.get("titre"),
            langue=entry.get("langue"), version_date=entry.get("version_date"),
        )
        for name, entry in documents.items()
    }


def load_chunks(root: Path, size: int, overlap: int) -> tuple[list[Chunk], list[str]]:
    """Walks root recursively and returns (chunks, issues for the ingestion report)."""
    if not root.is_dir():
        raise ValueError(f"Document directory does not exist: {root}")
    table = load_metadata(root)
    chunks: list[Chunk] = []
    issues: list[str] = []
    for path in sorted(root.rglob("*")):
        source = path.relative_to(root).as_posix()
        # Symbolic links are skipped: they could point outside the document folder.
        if path.is_symlink():
            issues.append(f"{source}: skipped symbolic link")
            continue
        if not path.is_file() or source == METADATA_FILE:
            continue
        if path.suffix.lower() not in SupportedExtensions:
            issues.append(f"{source}: unsupported format")
            continue
        # A broken or unreadable file is reported instead of stopping the whole ingestion.
        try:
            pages = strip_repeated_edges(read_pages(path))
        except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
            issues.append(f"{source}: extraction failed ({exc})")
            continue
        # Metadata of this file; a file missing from the table is still indexed, without it.
        meta = table.get(table_key(source)) if table is not None else None
        if table is not None and meta is None:
            issues.append(f"{source}: missing from {METADATA_FILE}")

        # Joins pages so that an article split by a page break stays in one piece.
        # offsets[i] is the start position of page numbers[i] in the full text.
        text, offsets, numbers = "", [], []
        for page, page_text in pages:
            if not page_text.strip():
                issues.append(f"{source}, p. {page}: no extractable text" if page else f"{source}: no extractable text")
                continue
            offsets.append(len(text))
            numbers.append(page)
            text += page_text + "\n"

        # Counts the passages of each article (or page) to number the readable ids.
        per_key: Counter[str] = Counter()
        for number, (start, end, article, part) in enumerate(split_spans(text, size, overlap), 1):
            # Finds the page of the first and last character of the passage.
            page = numbers[bisect_right(offsets, start) - 1]
            last = numbers[bisect_right(offsets, end - 1) - 1]
            page_fin = last if last != page else None
            # Stable id: the same passage gets the same id on every run (no re-embedding).
            digest = hashlib.sha256(f"{source}\0{number}\0{part}".encode()).hexdigest()[:24]
            # Without metadata: only the basic fields.
            if meta is None:
                chunks.append(Chunk(digest, source, page, part, article=article, page_fin=page_fin))
                continue
            key = article or f"p{page}"
            per_key[key] += 1
            chunks.append(Chunk(
                digest, source, page, part,
                chunk_id=readable_chunk_id(meta.source_id, article, meta.version_date, page, per_key[key]),
                source_id=meta.source_id, article=article, version_date=meta.version_date,
                langue=meta.langue, page_fin=page_fin, titre=meta.titre,
            ))
    return chunks, issues