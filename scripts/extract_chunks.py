#!/usr/bin/env python3
"""Extract verbatim drug-pipeline chunks from SEC EDGAR 10-K / 10-Q text.

Sources: full-text 10-K filings downloaded from SEC EDGAR (see
data/SOURCES.md) plus the 10-Q excerpts already curated in the sec-rag
corpus. Chunks are defined by (file, start_line, end_line) ranges chosen by
reading the filings; the text is copied verbatim (only whitespace
normalisation: collapse 3+ newlines, strip leading/trailing space).
No text is generated or paraphrased here.
"""
import json
import re
from pathlib import Path

EDGAR = Path("/tmp/edgar")
CORPUS = Path("/home/hatch/workspace/projects/sec-rag/data/corpus")
OUT = Path(__file__).resolve().parent.parent / "data" / "chunks.jsonl"

SOURCES = {
    "alny-10k": {
        "ticker": "ALNY", "form": "10-K", "filing_date": "2026-02-12",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1178670/000162828026007497/alny-20251231.htm",
        "path": EDGAR / "alny-10k.txt",
    },
    "wve-10k": {
        "ticker": "WVE", "form": "10-K", "filing_date": "2026-02-26",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1631574/000119312526073472/wve-20251231.htm",
        "path": EDGAR / "wve-10k.txt",
    },
    "ionis-10k": {
        "ticker": "IONS", "form": "10-K", "filing_date": "2026-02-26",
        "source_url": "https://www.sec.gov/Archives/edgar/data/874015/000087401526000115/form10k.htm",
        "path": EDGAR / "ionis-10k.txt",
    },
    "arwr-10k": {
        "ticker": "ARWR", "form": "10-K", "filing_date": "2026-11-12",
        "source_url": "https://www.sec.gov/Archives/edgar/data/879407/000087940726000078/arwr-20260930.htm",
        "path": EDGAR / "arwr-10k.txt",
    },
    "wve-10q": {
        "ticker": "WVE", "form": "10-Q", "filing_date": "2026-10-27",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1631574/000119312526432714/wve-20260930.htm",
        "path": CORPUS / "wve-10q-2026-10-27.txt",
    },
    "alny-10q": {
        "ticker": "ALNY", "form": "10-Q", "filing_date": "2026-10-29",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1178670/000117867026000076/alny-20260930.htm",
        "path": CORPUS / "alny-10q-2026-10-29.txt",
    },
    "wve-10k-excerpt": {
        "ticker": "WVE", "form": "10-K", "filing_date": "2026-02-26",
        "source_url": "https://www.sec.gov/Archives/edgar/data/1631574/000119312526073472/wve-20251231.htm",
        "path": CORPUS / "wve-10k-2026-02-26.txt",
    },
}

# (chunk_id, source_key, start_line_1based, end_line_1based_inclusive)
CHUNKS = [
    ("alny-amvuttra", "alny-10k", 2577, 2583),
    ("alny-onpattro", "alny-10k", 2584, 2593),
    ("alny-nucresiran", "alny-10k", 2594, 2601),
    ("alny-givlaari", "alny-10k", 2602, 2605),
    ("alny-oxlumo", "alny-10k", 2606, 2614),
    ("alny-leqvio", "alny-10k", 2615, 2619),
    ("alny-qfitlia", "alny-10k", 2620, 2626),
    ("alny-zilebesiran", "alny-10k", 2627, 2633),
    ("alny-cemdisiran", "alny-10k", 2635, 2637),
    ("alny-elebsiran", "alny-10k", 2638, 2645),
    ("alny-mivelsiran", "alny-10k", 2647, 2652),
    ("alny-htt02", "alny-10k", 2653, 2656),
    ("alny-6400", "alny-10k", 2659, 2662),
    ("wve-007-mech", "wve-10k", 1343, 1352),
    ("wve-007-inlight", "wve-10k", 1366, 1374),
    ("wve-006-mech", "wve-10k", 1389, 1394),
    ("wve-006-data", "wve-10k", 1395, 1410),
    ("wve-008-10k", "wve-10k", 1411, 1421),
    ("wve-n531-mech", "wve-10k", 1436, 1436),
    ("wve-n531-data", "wve-10k", 1437, 1454),
    ("wve-003", "wve-10k", 1469, 1478),
    ("wve-008-10q", "wve-10q", 1, 1),
    ("wve-003-n531-10q", "wve-10q", 2, 3),
    ("wve-bifunctional-neg", "wve-10q", 4, 15),
    ("wve-prism-neg", "wve-10k-excerpt", 1, 12),
    ("alny-10q-risk-neg", "alny-10q", 1, 8),
    ("ionis-tryngolza", "ionis-10k", 477, 493),
    ("ionis-dawnzera", "ionis-10k", 494, 504),
    ("ionis-wainua", "ionis-10k", 505, 520),
    ("ionis-spinraza", "ionis-10k", 521, 536),
    ("ionis-qalsody", "ionis-10k", 543, 556),
    ("ionis-tegsedi", "ionis-10k", 568, 575),
    ("ionis-waylivra", "ionis-10k", 576, 598),
    ("ionis-olezarsen-shtg", "ionis-10k", 599, 611),
    ("ionis-zilganersen", "ionis-10k", 612, 621),
    ("ionis-obudanersen", "ionis-10k", 622, 636),
    ("ionis-bepirovirsen", "ionis-10k", 637, 643),
    ("ionis-eplontersen-cm", "ionis-10k", 644, 657),
    ("ionis-pelacarsen", "ionis-10k", 658, 672),
    ("ionis-sefaxersen", "ionis-10k", 673, 692),
    ("ionis-tofersen-pre", "ionis-10k", 693, 699),
    ("ionis-ulefnersen", "ionis-10k", 700, 712),
    ("arwr-redemplo", "arwr-10k", 1876, 1894),
    ("arwr-plozasiran-shtg", "arwr-10k", 1895, 1898),
    ("arwr-zodasiran", "arwr-10k", 1899, 1902),
    ("arwr-dimer", "arwr-10k", 1903, 1906),
    ("arwr-inhbe", "arwr-10k", 1907, 1908),
    ("arwr-alk7", "arwr-10k", 1909, 1910),
    ("arwr-rage", "arwr-10k", 1911, 1914),
    ("arwr-mapt", "arwr-10k", 1915, 1917),
    ("arwr-c3", "arwr-10k", 1918, 1920),
    ("arwr-cfb", "arwr-10k", 1921, 1924),
    ("arwr-gsk4532990", "arwr-10k", 1929, 1932),
    ("arwr-daplusiran", "arwr-10k", 1933, 1935),
    ("arwr-fazirsiran", "arwr-10k", 1937, 1945),
    ("arwr-olpasiran", "arwr-10k", 1947, 1950),
    ("arwr-srp1001", "arwr-10k", 1951, 1954),
    ("arwr-srp1003", "arwr-10k", 1955, 1957),
    ("arwr-srp1002", "arwr-10k", 1958, 1960),
    ("arwr-srp1004", "arwr-10k", 1961, 1964),
]


def clean(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text.strip()


def main() -> None:
    cache = {}
    rows = []
    for chunk_id, src_key, start, end in CHUNKS:
        src = SOURCES[src_key]
        if src_key not in cache:
            cache[src_key] = src["path"].read_text(encoding="utf-8", errors="ignore").splitlines()
        lines = cache[src_key]
        assert 1 <= start <= end <= len(lines), (chunk_id, start, end, len(lines))
        text = clean("\n".join(lines[start - 1 : end]))
        rows.append({
            "chunk_id": chunk_id,
            "ticker": src["ticker"],
            "form": src["form"],
            "filing_date": src["filing_date"],
            "source_url": src["source_url"],
            "source_lines": [start, end],
            "text": text,
            "chars": len(text),
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    total = sum(r["chars"] for r in rows)
    print(f"wrote {len(rows)} chunks, {total} chars to {OUT}")
    for r in rows:
        print(f"  {r['chunk_id']:24s} {r['chars']:5d} chars")


if __name__ == "__main__":
    main()
