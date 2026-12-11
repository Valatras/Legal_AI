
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

SupportedExtensions = [".pdf", ".txt", ".md"] # Extententions of files that can be processed        



def read_pages(path: Path) -> list[tuple[int | None, str]]:
    """ Reads the document and returns a list of (page number, text) pairs. """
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
    text = result.stdout.decode("utf-8").removesuffix("\f").split("\f")
    return list(enumerate(text, start=1))

def strip_repeated_edges(pages: list[tuple[int | None, str]]) -> list[tuple[int | None, str]]:
    """Removes repeated headers and footers ("page 24 / 61", "Copyright Moniteur belge").

    The first or last line of a page is removed if, with digits and spaces normalised, it
    comes back at a page edge on at least 3 pages and half of the pages.
    """
    def key(line: str) -> str:
        return re.sub(r"[\d\s]+", "", line.strip().lower())
    def edges(text: str) -> list[str]:
        lines = [line for line in text.splitlines() if line.strip()]
        return lines[:1] + lines[-1:]
    filled = [text for _, text in pages if text.strip()]
    if len(filled) < 3:
        return pages
    edge_counts = Counter(k for text in filled for k in {key(line) for line in edges(text)})
    repeated = {k for k, n in edge_counts.items() if n >= max(3, 0.5 * len(filled))}
    cleaned = []
    for page, text in pages:
        lines = text.splitlines()
        filled_idx = [i for i, line in enumerate(lines) if line.strip()]
        drop = {i for i in filled_idx[:1] + filled_idx[-1:] if key(lines[i]) in repeated}
        cleaned.append((page, "\n".join(line for i, line in enumerate(lines) if i not in drop)))
    return cleaned
