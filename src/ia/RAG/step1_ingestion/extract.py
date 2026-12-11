"""Step 1 - Ingestion: reads raw text out of the documents (PDF, TXT, MD)."""

import re
import subprocess
from collections import Counter
from pathlib import Path

# File extensions the pipeline can read; any other file is reported and skipped.
SupportedExtensions = [".pdf", ".txt", ".md"]


def read_pages(path: Path) -> list[tuple[int | None, str]]:
    """Reads the document and returns a list of (page number, text) pairs."""
    if path.suffix.lower() != ".pdf":
        # For non-PDF files, read the entire content as a single page with no page number.
        return [(None, path.read_text(encoding="utf-8"))]
    # For PDF files, use the `pdftotext` command-line tool to extract text while preserving layout.
    result = subprocess.run(
        ["pdftotext", "-layout", "-q", str(path), "-"],
        capture_output=True,
        check=True,
        timeout=120,
    )
    # pdftotext separates pages with a form feed (\f); the last page also ends with one.
    text = result.stdout.decode("utf-8").removesuffix("\f").split("\f")
    # Pages are numbered from 1, like in a PDF reader.
    return list(enumerate(text, start=1))

def strip_repeated_edges(pages: list[tuple[int | None, str]]) -> list[tuple[int | None, str]]:
    """Removes repeated headers and footers ("page 24 / 61", "Copyright Moniteur belge").

    The first or last line of a page is removed if, with digits and spaces normalised, it
    comes back at a page edge on at least 3 pages and half of the pages.
    """
    # Comparison key of a line: lowercase, without digits or spaces,
    # so that "Page 3 / 61" and "Page 4 / 61" count as the same line.
    def key(line: str) -> str:
        return re.sub(r"[\d\s]+", "", line.strip().lower())

    # First and last non-empty lines of a page.
    def edges(text: str) -> list[str]:
        lines = [line for line in text.splitlines() if line.strip()]
        return lines[:1] + lines[-1:]

    # Too few pages to tell a real header from ordinary text: keep everything.
    filled = [text for _, text in pages if text.strip()]
    if len(filled) < 3:
        return pages
    # Counts on how many pages each edge line appears (once per page, hence the set).
    edge_counts = Counter(k for text in filled for k in {key(line) for line in edges(text)})
    repeated = {k for k, n in edge_counts.items() if n >= max(3, 0.5 * len(filled))}
    # Removes those lines, but only where they sit at the edge of a page.
    cleaned = []
    for page, text in pages:
        lines = text.splitlines()
        filled_idx = [i for i, line in enumerate(lines) if line.strip()]
        drop = {i for i in filled_idx[:1] + filled_idx[-1:] if key(lines[i]) in repeated}
        cleaned.append((page, "\n".join(line for i, line in enumerate(lines) if i not in drop)))
    return cleaned
