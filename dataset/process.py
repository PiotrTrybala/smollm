from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re
from bs4 import BeautifulSoup

dump_dir = Path("./raw/dump").resolve()
books_dir = dump_dir / "books"
output_path = Path("./output.txt")

BOOK_ID_FILE = re.compile(r"\A[0-9]+\.json\z")
TAB_RE = re.compile(r"\t+")

subdirectories = [
    p for p in sorted(books_dir.iterdir())
    if p.is_file() and BOOK_ID_FILE.match(p.name)
]


def process_book(sub: Path) -> str | None:
    print(f"\topening {sub}")
    with open(sub, mode="r", encoding="utf-8") as f:
        book = json.load(f)

    title = book["title"]
    fmt = book["formats"][0]["format"]
    path = book["formats"][0]["path"]
    print(f"\ttitle = {title}, format = {fmt}, path = {path}")

    source = dump_dir / path
    with open(source, mode="r", encoding="utf-8") as f:
        html = f.read()

    soup = BeautifulSoup(html, "html.parser")
    body = soup.body
    if body is None:
        return None

    for el in body.select("#html-reader-controls, script, style"):
        el.decompose()

    text = body.get_text(" ", strip=True)
    return TAB_RE.sub("", text)


print(f"found {len(subdirectories)} sources")

with (
    open(output_path, mode="w", encoding="utf-8") as output_file,
    ThreadPoolExecutor(max_workers=8) as executor,
):
    for text in executor.map(process_book, subdirectories):
        if text is not None:
            output_file.write(text)
