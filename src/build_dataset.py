#!/usr/bin/env python3
"""Build the SFT dataset from hand-labeled SEC filing chunks.

Each chunk yields up to four examples (one per prompt template):
  T1 extract-all   - extract every drug program in the excerpt (main task)
  T2 single-drug   - extract one named drug's full record
  T3 list-names    - list drug names only
  T4 mechanism     - mechanism of action + target for one named drug

Split is by CHUNK (never by example) so no excerpt appears in both
train and test. Known limitation (see docs/eval-report.md): a few drugs
appear in both splits via different excerpts (e.g. olezarsen as TRYNGOLZA
in train and for sHTG in test); the test facts themselves (trials,
milestones) are unseen. The split therefore measures extraction from
unseen excerpts, not unseen drugs.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

SYSTEM = (
    "You are a biomedical information extraction assistant. "
    "Extract drug development programs from SEC filing excerpts. "
    "Return only valid JSON."
)

TEST_CHUNKS = {
    "alny-oxlumo", "alny-elebsiran", "alny-htt02",
    "wve-006-mech", "wve-006-data", "wve-n531-mech", "wve-n531-data",
    "ionis-dawnzera", "ionis-olezarsen-shtg", "ionis-sefaxersen",
    "arwr-zodasiran", "arwr-mapt", "arwr-fazirsiran", "arwr-srp1003",
    "wve-bifunctional-neg",
}

FIELDS = ["name", "aliases", "mechanism_of_action", "target",
          "indication", "status", "clinical_trials", "upcoming_milestones"]


def program_record(p):
    return {f: p.get(f, "" if f not in ("aliases", "clinical_trials", "upcoming_milestones") else [])
            for f in FIELDS}


def build_examples(chunk, programs):
    text = chunk["text"]
    examples = []
    # T1: extract all
    out = {"programs": [program_record(p) for p in programs]}
    examples.append({
        "template": "extract_all",
        "instruction": (
            "Extract all drug development programs described in the following "
            "SEC filing excerpt. Return a JSON object with a \"programs\" list; "
            "each program has fields: name, aliases, mechanism_of_action, target, "
            "indication, status, clinical_trials, upcoming_milestones. Use an empty "
            "string or empty list for fields not stated in the excerpt. Return only JSON."
        ),
        "output": json.dumps(out, ensure_ascii=False),
    })
    # T3: list names
    examples.append({
        "template": "list_names",
        "instruction": (
            "List the names of all drug development programs described in the "
            "following SEC filing excerpt. Return a JSON object {\"drugs\": [...]} "
            "with the drug names only. If none are described, return {\"drugs\": []}. "
            "Return only JSON."
        ),
        "output": json.dumps({"drugs": [p["name"] for p in programs]}, ensure_ascii=False),
    })
    for p in programs:
        # T2: single drug
        examples.append({
            "template": "single_drug",
            "instruction": (
                f"For the drug {p['name']} described in the following SEC filing "
                "excerpt, extract its mechanism of action, target, indication, status, "
                "clinical trials and upcoming milestones. Return a JSON object with "
                "fields: name, aliases, mechanism_of_action, target, indication, status, "
                "clinical_trials, upcoming_milestones. Use an empty string or empty list "
                "for fields not stated in the excerpt. Return only JSON."
            ),
            "output": json.dumps(program_record(p), ensure_ascii=False),
        })
        # T4: mechanism + target
        examples.append({
            "template": "mechanism",
            "instruction": (
                f"What is the mechanism of action and target of {p['name']} according "
                "to the following SEC filing excerpt? Return a JSON object with fields: "
                "name, mechanism_of_action, target. Return only JSON."
            ),
            "output": json.dumps(
                {"name": p["name"], "mechanism_of_action": p.get("mechanism_of_action", ""),
                 "target": p.get("target", "")}, ensure_ascii=False),
        })
    for ex in examples:
        ex["chunk_id"] = chunk["chunk_id"]
        ex["ticker"] = chunk["ticker"]
        ex["system"] = SYSTEM
        ex["input"] = chunk["text"]
    return examples


def main():
    chunks = [json.loads(l) for l in open(DATA / "chunks.jsonl")]
    labels = json.load(open(DATA / "labels.json"))
    train, test = [], []
    for chunk in chunks:
        programs = labels[chunk["chunk_id"]]["programs"]
        # Validation 1: every program name (or an alias) must appear verbatim
        # in the chunk text (case-insensitive) - labels are derived from the text.
        low = chunk["text"].lower()
        for p in programs:
            names = [p["name"]] + list(p.get("aliases", []))
            assert any(n.lower() in low for n in names), (chunk["chunk_id"], p["name"])
        # Validation 2: every example output must be valid JSON.
        examples = build_examples(chunk, programs)
        for ex in examples:
            json.loads(ex["output"])
        (test if chunk["chunk_id"] in TEST_CHUNKS else train).extend(examples)
    for split, rows in (("train", train), ("test", test)):
        with open(DATA / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"train={len(train)} test={len(test)} total={len(train)+len(test)}")
    print("train templates:", Counter(r["template"] for r in train))
    print("test templates:", Counter(r["template"] for r in test))
    train_chunks = {r["chunk_id"] for r in train}
    test_chunks = {r["chunk_id"] for r in test}
    assert not train_chunks & test_chunks
    print(f"train chunks={len(train_chunks)} test chunks={len(test_chunks)}")


if __name__ == "__main__":
    main()
