"""Eval-harness tests on fixtures (no model needed)."""
import json

from src.evaluate import extract_json, list_f1, match_programs, score_program_pair, token_f1


def test_token_f1_identical_and_disjoint():
    assert token_f1("RNAi therapeutic targeting TTR", "RNAi therapeutic targeting TTR") == 1.0
    assert token_f1("obesity", "hypertension") == 0.0
    assert 0.0 < token_f1("Phase 3 trial in hypertension", "Phase 3 trial") < 1.0


def test_extract_json_finds_object_and_returns_none_without():
    assert extract_json('{"programs": []} trailing') == {"programs": []}
    assert extract_json("no json here") is None
    assert extract_json('prefix {"a": 1} suffix') == {"a": 1}


def test_match_programs_case_insensitive():
    pred = [{"name": "amvuttra"}, {"name": "InventedDrug"}]
    gold = [{"name": "AMVUTTRA"}, {"name": "ONPATTRO"}]
    pairs, un_pred, un_gold = match_programs(pred, gold)
    assert len(pairs) == 1 and pairs[0][1]["name"] == "AMVUTTRA"
    assert [p["name"] for p in un_pred] == ["InventedDrug"]
    assert [g["name"] for g in un_gold] == ["ONPATTRO"]


def test_score_program_pair_skips_empty_gold_fields():
    pred = {"mechanism_of_action": "RNAi targeting TTR", "target": "TTR",
            "indication": "ATTR", "status": "Approved",
            "aliases": [], "clinical_trials": [], "upcoming_milestones": []}
    gold = {"mechanism_of_action": "RNAi targeting TTR", "target": "TTR",
            "indication": "ATTR amyloidosis", "status": "Approved",
            "aliases": [], "clinical_trials": [], "upcoming_milestones": []}
    scores = score_program_pair(pred, gold)
    assert scores["mechanism_of_action"] == 1.0
    assert scores["status__em"] == 1.0
    assert "aliases" not in scores  # empty gold list is skipped


def test_list_f1_partial_overlap():
    assert list_f1(["a", "b"], ["a", "b"]) == 1.0
    assert list_f1([], ["a"]) == 0.0
    assert list_f1(["a"], []) == 0.0
    assert list_f1([], []) == 1.0


def test_list_f1_handles_dict_items_from_model_json():
    # Free-form model output may put objects in a list field, e.g.
    # clinical_trials: [{"phase": "Phase 1", "nct": "NCT00000000"}].
    # Scoring must flatten them, not crash (regression: eval died on this).
    assert list_f1([{"phase": "Phase 1 trial", "nct": "NCT00000000"}],
                   ["Phase 1 trial NCT00000000"]) == 1.0
    pred = {"clinical_trials": [{"phase": "Phase 1", "status": "ongoing"}]}
    gold = {"clinical_trials": ["Phase 1 trial ongoing"]}
    scores = score_program_pair(pred, gold)
    assert 0.0 < scores["clinical_trials"] <= 1.0


def test_evaluate_list_names_detail_is_dict_not_recall():
    # Regression: a `rec` variable shadowed the record dict in the
    # list_names branch, so those detail entries were floats (the recall).
    from src.evaluate import evaluate
    rows = [{
        "chunk_id": "x", "template": "list_names",
        "messages": [{"role": "user", "content": "list the drugs"}],
        "output": json.dumps({"drugs": ["AMVUTTRA", "ONPATTRO"]}),
    }]
    summary, details = evaluate(None, None, rows, "test",
                                raw=['{"drugs": ["AMVUTTRA", "ONPATTRO"]}'])
    assert summary["name_f1"] == 1.0
    assert isinstance(details[0], dict) and details[0]["parsed"] is True
    assert details[0]["chunk_id"] == "x"


def test_smoke_train_module_imports():
    # The training entrypoint must import cleanly (it is exercised for real
    # by the smoke run; CI does not run training).
    import src.train  # noqa: F401
    import src.data  # noqa: F401
