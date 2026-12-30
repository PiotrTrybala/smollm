from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import os
import numpy as np
import tiktoken
from tqdm import tqdm

train_jsonl_path = Path("./output/train.jsonl")
val_jsonl_path = Path("./output/val.jsonl")

bin_dir = Path("./bin")
bin_dir.mkdir(parents=True, exist_ok=True)

train_output_path = bin_dir / "train.bin"
val_output_path = bin_dir / "val.bin"
meta_output_path = bin_dir / "meta.json"

ENCODING_NAME = "gpt2"
DTYPE = np.uint16
CHUNK_LINES = 64

# Worker-local state (initialized per process)
_ENC = None
_EOT = None


def _init_worker() -> None:
    global _ENC, _EOT
    _ENC = tiktoken.get_encoding(ENCODING_NAME)
    _EOT = _ENC.eot_token


def _tokenize_line(line: str) -> tuple[str, int, list[int]] | None:
    stripped = line.strip()
    if not stripped:
        return None

    book = json.loads(stripped)
    book_id = str(book.get("id", ""))
    text = str(book.get("text", "")).strip()
    if not text:
        return None

    ids = _ENC.encode(text, disallowed_special=())
    ids.append(_EOT)
    return book_id, len(ids), ids


def process_dataset_to_binary(
    input_path: Path,
    output_path: Path,
    workers: int,
) -> dict:
    total_tokens = 0
    book_count = 0

    with (
        input_path.open("r", encoding="utf-8") as src,
        output_path.open("wb") as dst,
        ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool,
        tqdm(desc=f"Tokenizing {input_path.name}", unit="book") as pbar,
    ):
        batch: list[str] = []
        pending = set()

        def submit_batch(lines: list[str]) -> None:
            for ln in lines:
                pending.add(pool.submit(_tokenize_line, ln))

        def drain_one(fut) -> None:
            nonlocal total_tokens, book_count
            res = fut.result()
            if res is None:
                return
            _book_id, n_tokens, ids = res
            arr = np.asarray(ids, dtype=DTYPE)
            arr.tofile(dst)

            total_tokens += n_tokens
            book_count += 1
            pbar.set_postfix(books=book_count, tokens=total_tokens)
            pbar.update(1)

        for line in src:
            batch.append(line)
            if len(batch) >= CHUNK_LINES:
                submit_batch(batch)
                batch.clear()
                # Bound in-flight memory when books are large
                while len(pending) >= workers * 4:
                    done = next(as_completed(pending))
                    pending.remove(done)
                    drain_one(done)

        if batch:
            submit_batch(batch)

        for fut in as_completed(pending):
            drain_one(fut)

    return {
        "input": str(input_path),
        "output": str(output_path),
        "books": book_count,
        "tokens": total_tokens,
    }


def main() -> None:
    workers = min(os.cpu_count() or 4, 8)
    enc = tiktoken.get_encoding(ENCODING_NAME)

    meta = {
        "encoding": ENCODING_NAME,
        "vocab_size": enc.n_vocab,
        "eot_token": enc.eot_token,
        "dtype": np.dtype(DTYPE).name,
        "splits": {},
    }

    for split_name, src_path, dst_path in [
        ("train", train_jsonl_path, train_output_path),
        ("val", val_jsonl_path, val_output_path),
    ]:
        if not src_path.is_file():
            tqdm.write(f"Skipping {split_name}: {src_path} not found")
            continue
        stats = process_dataset_to_binary(src_path, dst_path, workers=workers)
        meta["splits"][split_name] = stats
        tqdm.write(
            f"{split_name}: {stats['books']} books, {stats['tokens']:,} tokens -> {dst_path}"
        )

    meta_output_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tqdm.write(f"Wrote metadata to {meta_output_path}")


if __name__ == "__main__":
    main()
