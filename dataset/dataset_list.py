"""List the number of tokens in the tokenized dataset.

Usage: modal run gpt_list.py [--out-subdir bin]
"""

import json
from pathlib import Path

import modal

APP_NAME = "gpt-list"
OUT_MOUNT = Path("/data")

# Bytes per token for each dtype the tokenizer might have used.
TOKEN_BYTES = {"uint16": 2, "uint32": 4}

image = modal.Image.debian_slim(python_version="3.11")
dataset_vol = modal.Volume.from_name("gpt-dataset-vol")
app = modal.App(APP_NAME)


def count_tokens(bin_dir: Path) -> dict:
    meta_path = bin_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found: run the tokenizer first")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    token_bytes = TOKEN_BYTES[meta["dtype"]]

    splits = {}
    for name in ("train", "val"):
        path = bin_dir / f"{name}.bin"
        if not path.is_file():
            continue

        # The .bin file is a flat array of token ids, so its size gives the count.
        tokens, remainder = divmod(path.stat().st_size, token_bytes)
        if remainder:
            raise ValueError(f"{path} is truncated or has the wrong dtype")

        info = meta["splits"].get(name, {})
        splits[name] = {
            "tokens": tokens,
            "books": info.get("books"),
            "matches_meta": tokens == info.get("tokens"),
        }

    return {
        "encoding": meta["encoding"],
        "splits": splits,
        "total_tokens": sum(s["tokens"] for s in splits.values()),
    }


@app.function(image=image, volumes={str(OUT_MOUNT): dataset_vol})
def list_tokens(out_subdir: str = "bin") -> dict:
    return count_tokens(OUT_MOUNT / out_subdir)


@app.local_entrypoint()
def main(out_subdir: str = "bin") -> None:
    result = list_tokens.remote(out_subdir)

    print(f"Encoding: {result['encoding']}")
    for name, split in result["splits"].items():
        books = "?" if split["books"] is None else f"{split['books']:,}"
        warning = "" if split["matches_meta"] else "  (differs from meta.json!)"
        print(f"{name:<6}{split['tokens']:>16,} tokens  {books} books{warning}")
    print(f"{'total':<6}{result['total_tokens']:>16,} tokens")