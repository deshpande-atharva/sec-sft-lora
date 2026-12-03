#!/usr/bin/env python3
"""Convert downloaded SEC EDGAR filing HTML to clean text.

This is the first step of the data pipeline: the .htm files downloaded
from EDGAR (see data/SOURCES.md) are stripped to text so that
extract_chunks.py can window them by line number. Only stdlib +
BeautifulSoup are used; no text is generated or altered beyond
whitespace normalisation.
"""
import html
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup


def strip_file(htm_path: Path, txt_path: Path) -> int:
    soup = BeautifulSoup(htm_path.read_text(encoding="utf-8", errors="ignore"),
                         "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = html.unescape(text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    txt_path.write_text(text.strip() + "\n")
    return len(text)


if __name__ == "__main__":
    src_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    for htm in sorted(src_dir.glob("*.htm")):
        n = strip_file(htm, out_dir / (htm.stem + ".txt"))
        print(f"{htm.name} -> {n} chars")
