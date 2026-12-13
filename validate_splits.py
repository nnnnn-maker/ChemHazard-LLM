"""Validate the paper inputs without releasing individual identifiers."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from build_pubchem_coarse_sft_dataset import LABEL_NAMES
from build_pubchem_coarse_scaffold_sft_dataset import scaffold_from_smiles

CONFIG = json.loads(Path(__file__).with_name("paper_protocol.json").read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checksum(file):
    with file.open("rb") as src:
        h = hashlib.sha256()
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_file(path):
    h = hashlib.sha256()
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            h.update((json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                                 allow_nan=False) + "\n").encode())
            rows.append(row)
    return rows, h.hexdigest()


def verify(root):
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.warning")
    with (root / "sources/coarse.csv").open(encoding="utf-8-sig", newline="") as stream:
        reference = {row["CID"]: row for row in csv.DictReader(stream) if int(row["num_coarse_labels"]) > 0}
    require(len(reference) == CONFIG["pubchem_n"], "PubChem reference population differs")
    keys = {row["InChIKey"].strip().upper() for row in reference.values()}
    groups = {}
    report = {}
    for rel, spec in CONFIG["files"].items():
        rows, digest = inspect_file(root / "data" / rel)
        ids = [str(row["id"]) for row in rows]
        counts = Counter(ids)
        require((len(rows), len(counts)) == (spec["rows"], spec["unique"]), f"{rel}: unexpected size")
        part, name = rel.split("/")
        for row, cid in zip(rows, ids):
            labels = row["labels"]
            require(set(labels) == set(LABEL_NAMES), f"{rel}: label schema")
            users = [m["content"] for m in row["messages"] if m["role"] == "user"]
            require(len(users) == 1 and not re.search(
                r"(?im)^\s*(?:-\s*)?(?:Pictograms|H_Statements|GHS_Classifications|Direct GHS evidence|H codes?)\s*:",
                users[0]), f"{rel}: unexpected evidence field or missing prompt")
            if part == "nite":
                key = row["provenance"]["inchikey"].strip().upper()
                require(key and key not in keys, "Full InChIKey overlap or empty key")
                require(all(v in (0, 1, None) and row["label_mask"][k] == int(v is not None)
                            for k, v in labels.items()), "External mask mismatch")
                require("- Signal_Word:" not in users[0], "NITE routing assumption violated")
            else:
                require(cid in reference and all(int(reference[cid]["label_" + k]) == v
                                               for k, v in labels.items()), f"{rel}: reference mismatch")
                repeat = name == "train.jsonl" and any(labels[k] for k in CONFIG["repeat_labels"])
                require(counts[cid] == (CONFIG["repeat_factor"] if repeat else 1), f"{rel}: repetition")
        if part == "nite":
            require(len({r["provenance"]["inchikey"] for r in rows}) == len(rows), "Duplicate NITE key")
            cells = sum(sum(r["label_mask"].values()) for r in rows)
            require(cells == CONFIG["nite_cells"], "NITE coverage differs")
        else:
            groups[rel] = set(ids)
        require(digest == spec["sha256"], f"{rel}: record content or ordering differs from the paper")
        report[rel] = {"rows": len(rows), "unique": len(counts), "sha256": digest}
    require(groups["main/train_raw9244.jsonl"] == groups["main/train.jsonl"], "Raw train ID mismatch")
    for part in ("main", "scaffold"):
        seen, scaffolds = set(), set()
        for subset in ("train", "val", "test"):
            ids = groups[f"{part}/{subset}.jsonl"]
            require(not (seen & ids), f"{part}: split ID overlap")
            seen.update(ids)
            if part == "scaffold":
                current = {scaffold_from_smiles(reference[i]["ConnectivitySMILES"]) for i in ids}
                require(not (scaffolds & current), "Scaffold overlap")
                scaffolds.update(current)
        require(seen == set(reference), f"{part}: incomplete coverage")
    print("Validated both PubChem splits and the masked NITE set.")
    return report
