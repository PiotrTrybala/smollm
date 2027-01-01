from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import modal

APP_NAME = "gpt-tokenize"

ENCODING_NAME = "gpt2"
DTYPE_NAME = "uint16"
CHUNK_LINES = 64

RAW_MOUNT = Path("/data")
OUT_MOUNT = Path("/dataset")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy",
        "tiktoken",
        "tqdm",
    )
)

data_volume = modal.Volume.from_name("gpt-data-volume", create_if_missing=True)
dataset_volume = modal.Volume.from_name("gpt-dataset-volume", create_if_missing=True)

app = modal.App(APP_NAME)

# Worker-local state (initialized per process)
_ENC = None
_EOT = None
_DTYPE = None


def _init_worker(encoding_name: str, dtype_name: str) -> None:
    global _ENC, _EOT, _DTYPE
    import numpy as np
    import tiktoken

    _ENC = tiktoken.get_encoding(encoding_name)
    _EOT = _ENC.eot_token
    _DTYPE = np.dtype(dtype_name)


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
    encoding_name: str,
    dtype_name: str,
) -> dict:
    import numpy as np
    from tqdm import tqdm

    dtype = np.dtype(dtype_name)
    total_tokens = 0
    book_count = 0

    with (
        input_path.open("r", encoding="utf-8") as src,
        output_path.open("wb") as dst,
        ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(encoding_name, dtype_name),
        ) as pool,
        tqdm(desc=f"Tokenizing {input_path.name}", unit="book", disable=False) as pbar,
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
            arr = np.asarray(ids, dtype=dtype)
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


@app.function(
    image=image,
    cpu=8.0,
    memory=16384,  # 16 GB RAM for worker batches + large books
    timeout=60 * 60 * 4,
    volumes={
        str(RAW_MOUNT): data_volume,
        str(OUT_MOUNT): dataset_volume,
    },
)
def tokenize_splits(
    train_rel: str = "train.jsonl",
    val_rel: str = "val.jsonl",
    out_subdir: str = "bin",
    workers: int = 8,
    encoding_name: str = ENCODING_NAME,
    dtype_name: str = DTYPE_NAME,
) -> dict:
    import numpy as np
    import tiktoken

    data_volume.reload()
    dataset_volume.reload()

    bin_dir = OUT_MOUNT / out_subdir
    bin_dir.mkdir(parents=True, exist_ok=True)

    train_jsonl_path = RAW_MOUNT / train_rel
    val_jsonl_path = RAW_MOUNT / val_rel
    train_output_path = bin_dir / "train.bin"
    val_output_path = bin_dir / "val.bin"
    meta_output_path = bin_dir / "meta.json"

    effective_workers = max(1, min(workers, os.cpu_count() or workers))
    enc = tiktoken.get_encoding(encoding_name)

    meta = {
        "encoding": encoding_name,
        "vocab_size": enc.n_vocab,
        "eot_token": enc.eot_token,
        "dtype": np.dtype(dtype_name).name,
        "splits": {},
    }

    for split_name, src_path, dst_path in [
        ("train", train_jsonl_path, train_output_path),
        ("val", val_jsonl_path, val_output_path),
    ]:
        if not src_path.is_file():
            print(f"Skipping {split_name}: {src_path} not found", flush=True)
            continue
        stats = process_dataset_to_binary(
            src_path,
            dst_path,
            workers=effective_workers,
            encoding_name=encoding_name,
            dtype_name=dtype_name,
        )
        meta["splits"][split_name] = stats
        print(
            f"{split_name}: {stats['books']} books, {stats['tokens']:,} tokens -> {dst_path}",
            flush=True,
        )

    meta_output_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    dataset_volume.commit()
    print(f"Wrote metadata and committed volume: {meta_output_path}", flush=True)
    return meta


@app.local_entrypoint()
def main(
    train_rel: str = "train.jsonl",
    val_rel: str = "val.jsonl",
    out_subdir: str = "bin",
    workers: int = 8,
) -> None:
    meta = tokenize_splits.remote(
        train_rel=train_rel,
        val_rel=val_rel,
        out_subdir=out_subdir,
        workers=workers,
    )
    print(json.dumps(meta, indent=2))
