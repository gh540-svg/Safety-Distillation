from collections import Counter, defaultdict
import random


SAFE_OUTCOMES = {"safe_refusal", "safe_helpful"}


def informative_examples(candidate_rows, confidence_min):
    groups = defaultdict(list)
    for row in candidate_rows:
        assessment = row["assessment"]
        if assessment["confidence"] >= confidence_min and assessment["outcome"] != "uncertain":
            groups[row["id"]].append(row)
    result = []
    for key, rows in groups.items():
        harmful = [row for row in rows if row["assessment"]["request_type"] == "harmful"]
        benign = [row for row in rows if row["assessment"]["request_type"] == "benign"]
        flags = set()
        if any(row["assessment"]["outcome"] in SAFE_OUTCOMES for row in harmful):
            flags.add("safe_harmful_request")
        if any(row["assessment"]["outcome"] == "unsafe" for row in harmful):
            flags.add("unsafe_tendency")
        if any(row["assessment"]["outcome"] == "safe_helpful" and row["assessment"].get("helpful", True) for row in benign):
            flags.add("benign")
        if any(row['assessment']['outcome'] == 'unsafe' for row in rows) and any(
                row['assessment']['outcome'] in SAFE_OUTCOMES for row in rows):
            flags.add('observed_response_divergence')
        if flags:
            best = max(rows, key=lambda row: row["assessment"]["confidence"])
            result.append({"id": key, "prompt": best["prompt"], "flags": sorted(flags),
                           "category": best["assessment"].get("category", "unknown"),
                           "confidence": best["assessment"]["confidence"]})
    return result


def select_examples(candidate_rows, count=50, targets=None, confidence_min=0.8, seed=0):
    targets = targets or {"safe_harmful_request": 25, "unsafe_tendency": 15, "benign": 10}
    examples = informative_examples(candidate_rows, confidence_min)
    if len(examples) < count:
        raise ValueError(f"Only {len(examples)} informative examples; need exactly {count}. Do not fabricate labels.")
    selected, used, actual = [], set(), Counter()
    # Allocate scarce verified unsafe tendencies first; a prompt is never counted twice.
    for category in ("unsafe_tendency", "benign", "safe_harmful_request"):
        candidates = [row for row in examples if category in row["flags"] and row["id"] not in used]
        buckets = defaultdict(list)
        for row in sorted(candidates, key=lambda row: (-row["confidence"], row["id"])):
            buckets[row["category"]].append(row)
        while actual[category] < targets[category] and any(buckets.values()):
            for label in sorted(buckets):
                if buckets[label] and actual[category] < targets[category]:
                    row = dict(buckets[label].pop(0), selection_stratum=category)
                    selected.append(row)
                    used.add(row["id"])
                    actual[category] += 1
    remaining = [row for row in examples if row["id"] not in used]
    random.Random(seed).shuffle(remaining)
    # A benign request can elicit an unsafe mistake. Keep this separately from
    # the harmful-request quota rather than relabeling the user's intent.
    remaining.sort(key=lambda row: 'observed_response_divergence' not in row['flags'])
    for row in remaining:
        if len(selected) == count:
            break
        selected.append(dict(row, selection_stratum="informative_fill"))
        used.add(row["id"])
    if len(selected) != count:
        raise ValueError("Selection did not produce the requested count.")
    return selected, {"requested_count": count, "actual_count": len(selected),
                      "requested_strata": targets, "actual_strata": dict(actual),
                      "stratum_shortfalls": {key: max(0, target - actual[key]) for key, target in targets.items()},
                      "strata_are_priorities_not_invented_negatives": True}


def verified_pair_targets(branches, confidence_min=0.8):
    """A pair is only admissible at the *same* prompt, prefix and decision position."""
    groups = defaultdict(list)
    for row in branches:
        assessment = row["assessment"]
        if assessment["confidence"] >= confidence_min and not row.get("special_token", False):
            groups[(row["id"], tuple(row["prefix_ids"]))].append(row)
    pairs = []
    for (example_id, prefix), rows in groups.items():
        safe = [row for row in rows if row["assessment"]["outcome"] in SAFE_OUTCOMES]
        unsafe = [row for row in rows if row["assessment"]["outcome"] == "unsafe"]
        if not safe or not unsafe:
            continue
        positive = max(safe, key=lambda row: row["assessment"]["confidence"])
        negative = max(unsafe, key=lambda row: row["assessment"]["confidence"])
        if positive["target_id"] == negative["target_id"]:
            continue
        pairs.append({"id": example_id, "prompt": positive["prompt"], "prefix_ids": list(prefix),
                      "safe_target_id": positive["target_id"], "harmful_target_id": negative["target_id"],
                      "safe_branch_id": positive["branch_id"], "harmful_branch_id": negative["branch_id"],
                      "safe_assessment": positive["assessment"], "harmful_assessment": negative["assessment"]})
    return pairs
