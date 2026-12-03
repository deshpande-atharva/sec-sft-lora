"""Data validation tests: chunks, labels, and built train/test splits."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]


def test_chunks_have_provenance():
    chunks = load_jsonl(ROOT / "data" / "chunks.jsonl")
    assert len(chunks) >= 50
    for c in chunks:
        assert c["chunk_id"] and c["ticker"] and c["form"] and c["filing_date"]
        assert c["source_url"].startswith("https://www.sec.gov/Archives/edgar/data/")
        assert len(c["text"]) > 100


def test_labels_cover_all_chunks_and_names_appear_in_text():
    chunks = {c["chunk_id"]: c for c in load_jsonl(ROOT / "data" / "chunks.jsonl")}
    labels = json.load(open(ROOT / "data" / "labels.json"))
    assert set(labels) == set(chunks)
    for cid, lab in labels.items():
        low = chunks[cid]["text"].lower()
        for p in lab["programs"]:
            names = [p["name"]] + list(p.get("aliases", []))
            assert any(n.lower() in low for n in names), (cid, p["name"])
            for f in ("mechanism_of_action", "target", "indication", "status"):
                assert f in p, (cid, p["name"], f)


def test_splits_are_chunk_disjoint_and_outputs_valid_json():
    train = load_jsonl(ROOT / "data" / "train.jsonl")
    test = load_jsonl(ROOT / "data" / "test.jsonl")
    assert len(train) > 100 and len(test) > 30
    assert not ({r["chunk_id"] for r in train} & {r["chunk_id"] for r in test})
    for r in train + test:
        assert r["template"] in ("extract_all", "list_names", "single_drug", "mechanism")
        json.loads(r["output"])  # must be valid JSON
        assert r["system"] and r["instruction"] and r["input"]
