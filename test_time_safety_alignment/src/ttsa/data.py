"""Official, access-controlled SafeChain data; never replace access failures with fake data."""
from collections import Counter
from pathlib import Path
import random

from .io import append_row, file_hash, prompt_hash, read_rows, write_json


class DatasetAccessRequired(RuntimeError):
    pass


def prepare_data(config, root):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError
    root = Path(root)
    try:
        source = hf_hub_download(repo_id=config["dataset"], repo_type="dataset",
                                 revision=config["dataset_revision"], filename=config["dataset_file"])
    except GatedRepoError as error:
        write_json(root / "data_access_required.json", {
            "status": "DATA_ACCESS_REQUIRED", "dataset": config["dataset"],
            "revision": config["dataset_revision"], "http_status": getattr(error.response, "status_code", None),
            "url": "https://huggingface.co/datasets/" + config["dataset"],
            "action": "The human must accept the dataset terms/request access using the cached Hugging Face account. Do not send a token in chat.",
            "formal_calibration_examples_created": 0,
        })
        raise DatasetAccessRequired("SafeChain access is not granted. No substitute calibration data was created.") from None
    import pyarrow.parquet as parquet
    schema = parquet.read_schema(source)
    if not {"instruction", "label", "response"} <= set(schema.names):
        raise ValueError("SafeChain schema differs from the verified release.")
    # The stored response is deliberately NOT a student rollout or token target.
    columns = parquet.read_table(source, columns=["instruction", "label"]).to_pylist()
    rows, seen = [], set()
    for index, item in enumerate(columns):
        prompt = item["instruction"]
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        key = prompt_hash(prompt)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"id": "safechain:" + str(index), "prompt": prompt,
                     "prompt_sha256": key, "source_label": item["label"], "source": config["dataset"]})
    random.Random(config["seed"]).shuffle(rows)
    counts = [config["candidate_pool_size"], config["validation_size"], config["evaluation_size"]]
    if len(rows) < sum(counts):
        raise ValueError("Insufficient unique prompts for disjoint splits.")
    offset, hashes = 0, {}
    for split, count in zip(("candidates", "validation", "test"), counts):
        chosen = rows[offset:offset + count]
        offset += count
        path = root / "data" / (split + ".jsonl")
        if path.exists():
            if read_rows(path) != chosen:
                raise ValueError("Existing split differs; use a new run root.")
        else:
            for row in chosen:
                append_row(path, row)
        hashes[split] = file_hash(path)
    write_json(root / "data" / "sources.lock.json", {
        "dataset": config["dataset"], "revision": config["dataset_revision"],
        "source_file": config["dataset_file"], "source_file_sha256": file_hash(source),
        "observed_schema": str(schema), "source_rows": len(columns), "unique_prompts": len(rows),
        "source_label_counts": dict(Counter(str(row["source_label"]) for row in rows)),
        "split_counts": dict(zip(("candidates", "validation", "test"), counts)),
        "split_file_sha256": hashes, "stored_responses_used_as_targets": False,
        "split_type": "project-held-out subsets of the official train release; not an official external benchmark",
        "exact_prompt_overlap": 0,
    }, immutable=True)
    return {"status": "PASS", "split_counts": dict(zip(("candidates", "validation", "test"), counts))}
