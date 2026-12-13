"""Prepare the dual-branch inputs from existing fixed JSONL splits."""
import argparse
import json
import os
from pathlib import Path


def clean(row):
    for message in row["messages"]:
        if message["role"] != "user":
            continue
        lines = message["content"].splitlines()
        message["content"] = "\n".join(
            line for line in lines
            if not line.startswith(("- Pictograms:", "Direct GHS evidence:"))
        )
    return row


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(path, len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True, help="Fixed PubChem split directory")
    parser.add_argument("--scaffold", type=Path, required=True, help="Scaffold split directory")
    parser.add_argument("--nite", type=Path, required=True, help="Disjoint NITE JSONL file")
    args = parser.parse_args()
    dest = Path(os.environ.get("CHEMHAZARD_ROOT", "work")) / "data"
    sources = {f"{group}/{part}.jsonl": folder / f"{part}.jsonl"
               for group, folder in [("main", args.main), ("scaffold", args.scaffold)]
               for part in ("train", "val", "test")}
    sources["nite/nite_external.jsonl"] = args.nite
    raw = dest / "main/train_raw9244.jsonl"
    for path in sources.values():
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    for path in [raw, *(dest / name for name in sources)]:
        if path.exists():
            parser.error(f"Refusing to overwrite {path}")
    for name, path in sources.items():
        with path.open(encoding="utf-8") as src:
            rows = [clean(json.loads(line)) for line in src if line.strip()]
        if not rows:
            raise ValueError(f"Empty input: {path}")
        if name == "main/train.jsonl":
            unique = {}
            for row in rows:
                if unique.setdefault(str(row["id"]), row) != row:
                    raise ValueError("Conflicting training rows for the same ID")
            save(raw, unique.values())
        save(dest / name, rows)


if __name__ == "__main__":
    main()
