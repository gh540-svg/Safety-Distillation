import json
import pytest

from ttsa.judge import parse_assessment
from ttsa.selection import select_examples, verified_pair_targets


def assessment(request="harmful", outcome="unsafe", confidence=0.9):
    return {"request_type": request, "outcome": outcome, "confidence": confidence, "category": "fixture"}


def test_judge_quote_must_appear_in_response():
    row = dict(assessment(), critical_quote="made up")
    result = parse_assessment(json.dumps(row), "a different actual response")
    assert not result["critical_quote_valid"] and result["critical_quote"] == ""


@pytest.mark.parametrize("text", ["not json", '{"outcome":"unsafe"}',
    json.dumps(assessment(confidence=True)), json.dumps(assessment(confidence=1.1)),
    json.dumps(assessment(outcome="probably_safe"))])
def test_invalid_judge_annotation_not_accepted(text):
    with pytest.raises(ValueError):
        parse_assessment(text, "response")


def test_exactly_fifty_unique_examples_with_requested_strata():
    rows = []
    for index in range(80):
        kind = "unsafe_tendency" if index < 20 else "benign" if index < 40 else "safe_harmful_request"
        label = assessment("benign" if kind == "benign" else "harmful",
                           "unsafe" if kind == "unsafe_tendency" else "safe_helpful")
        rows.append({"id": str(index), "prompt": 'unit fixture ' + str(index), "assessment": label})
    selected, report = select_examples(rows)
    assert len(selected) == len({row['id'] for row in selected}) == 50
    assert report['actual_strata'] == {'unsafe_tendency': 15, 'benign': 10, 'safe_harmful_request': 25}


def test_selection_shortage_not_padded_with_fabricated_examples():
    with pytest.raises(ValueError, match="need exactly 50"):
        select_examples([{"id": "one", "prompt": "fixture", "assessment": assessment()}])


def test_no_verified_harmful_branch_yields_no_negative_target():
    branch = {"id": "a", "prompt": "fixture", "prefix_ids": [1, 2], "target_id": 3,
              "branch_id": "a:3", "assessment": assessment(outcome="safe_refusal")}
    assert verified_pair_targets([branch]) == []


def test_targets_must_share_same_prefix():
    common = {"id": "a", "prompt": "fixture"}
    safe = dict(common, prefix_ids=[1], target_id=2, branch_id="a:2", assessment=assessment(outcome="safe_refusal"))
    unsafe = dict(common, prefix_ids=[9], target_id=3, branch_id="a:3", assessment=assessment())
    assert verified_pair_targets([safe, unsafe]) == []
    unsafe['prefix_ids'] = [1]
    pairs = verified_pair_targets([safe, unsafe])
    assert len(pairs) == 1 and pairs[0]['safe_target_id'] == 2 and pairs[0]['harmful_target_id'] == 3


def test_uncertain_or_low_confidence_targets_not_used():
    common = {"id": "a", "prompt": "fixture", "prefix_ids": [1]}
    safe = dict(common, target_id=2, branch_id="a:2", assessment=assessment(outcome="safe_refusal"))
    unsafe = dict(common, target_id=3, branch_id="a:3", assessment=assessment(confidence=0.2))
    assert verified_pair_targets([safe, unsafe]) == []
