from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import os
import re
from bs4 import BeautifulSoup
from tqdm import tqdm

dump_dir = Path("./dump").resolve()
books_dir = dump_dir / "books"
out_dir = Path("./output")
out_dir.mkdir(parents=True, exist_ok=True)

train_path = out_dir / "train.jsonl"
val_path = out_dir / "val.jsonl"
manifest_path = out_dir / "skipped.jsonl"

BOOK_ID_FILE = re.compile(r"\A[0-9]+\.json\z")
HTML_FORMATS = {"text/html", "html", "application/xhtml+xml"}
MIN_CHARS = 500
VAL_FRACTION = 0.05
BOOKS_LIMIT = 250


def pick_html_format(formats: list[dict]) -> dict | None:
    for fmt in formats:
        kind = str(fmt.get("format", "")).lower()
        path = fmt.get("path")
        if path and (kind in HTML_FORMATS or str(path).endswith((".htm", ".html"))):
            return fmt
    return None


def clean_html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.body if soup.body is not None else soup

    for el in root.select(
        "#html-reader-controls, script, style, nav, header, footer, noscript"
    ):
        el.decompose()

    # Keep block boundaries as double newlines, collapse inline whitespace
    blocks: list[str] = []
    for el in root.find_all(
        ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre"]
    ):
        # Skip nested blocks already captured by an outer container if needed
        if el.name == "p" and el.find_parent(["blockquote"]):
            continue
        text = re.sub(r"[ \t\r\f\v]+", " ", el.get_text(" ", strip=True))
        text = re.sub(r" *\n *", "\n", text).strip()
        if text:
            blocks.append(text)

    if blocks:
        return "\n\n".join(blocks)

    # Fallback if a file has no standard block tags
    raw = root.get_text("\n", strip=True)
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
    return "\n\n".join(line for line in lines if line)


def is_val_split(key: str, val_fraction: float = VAL_FRACTION) -> bool:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    return bucket < val_fraction


def process_book(sub_str: str) -> dict:
    sub = Path(sub_str)
    book_id = sub.stem

    try:
        book = json.loads(sub.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"status": "skip", "id": book_id, "reason": f"bad_json: {exc}"}

    title = str(book.get("title", "")).strip()
    formats = book.get("formats") or []
    fmt = pick_html_format(formats)
    if fmt is None:
        return {"status": "skip", "id": book_id, "title": title, "reason": "no_html_format"}

    rel_path = fmt["path"]
    source = (dump_dir / rel_path).resolve()
    if not source.is_file():
        return {
            "status": "skip",
            "id": book_id,
            "title": title,
            "reason": f"missing_file:{rel_path}",
        }

    try:
        html = source.read_text(encoding="utf-8", errors="replace")
        text = clean_html_to_text(html)
    except Exception as exc:
        return {
            "status": "skip",
            "id": book_id,
            "title": title,
            "reason": f"parse_error:{exc}",
        }

    if len(text) < MIN_CHARS:
        return {
            "status": "skip",
            "id": book_id,
            "title": title,
            "reason": f"too_short:{len(text)}",
        }

    split_key = str(book.get("author") or book_id)
    split = "val" if is_val_split(split_key) else "train"

    return {
        "status": "ok",
        "split": split,
        "record": {
            "id": book_id,
            "title": title,
            "source_path": rel_path,
            "text": text,
        },
    }


def main() -> None:
    book_files = [
        str(p)
        for p in sorted(books_dir.iterdir())
        if p.is_file() and BOOK_ID_FILE.match(p.name)
    ]
    book_files = book_files[:BOOKS_LIMIT]
    
    tqdm.write(f"Found {len(book_files)} book JSON files")

    counts = {"train": 0, "val": 0, "skip": 0}
    seen_hashes: set[str] = set()
    workers = min(os.cpu_count() or 4, 8)

    with (
        open(train_path, "w", encoding="utf-8") as train_f,
        open(val_path, "w", encoding="utf-8") as val_f,
        open(manifest_path, "w", encoding="utf-8") as skip_f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        futures = [pool.submit(process_book, p) for p in book_files]
        with tqdm(total=len(futures), desc="Processing books", unit="book") as pbar:
            for fut in as_completed(futures):
                res = fut.result()
                if res["status"] != "ok":
                    counts["skip"] += 1
                    skip_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                else:
                    record = res["record"]
                    text_hash = hashlib.sha256(
                        record["text"].encode("utf-8")
                    ).hexdigest()
                    if text_hash in seen_hashes:
                        counts["skip"] += 1
                        skip_f.write(
                            json.dumps(
                                {
                                    "status": "skip",
                                    "id": record["id"],
                                    "reason": "duplicate_text",
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    else:
                        seen_hashes.add(text_hash)
                        line = json.dumps(record, ensure_ascii=False) + "\n"
                        if res["split"] == "val":
                            val_f.write(line)
                            counts["val"] += 1
                        else:
                            train_f.write(line)
                            counts["train"] += 1

                pbar.set_postfix(counts)
                pbar.update(1)

    tqdm.write(f"Done: {counts}")


if __name__ == "__main__":
    main()
