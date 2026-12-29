from bs4 import BeautifulSoup
from pathlib import Path
import os
import json
import re

dump_dir = Path("./raw/dump").absolute()

books_dir = Path(os.path.join(dump_dir, "books"))
output_path = Path("./output.txt")

BOOK_ID_FILE = re.compile(r"\A[0-9]+\.json\z")

subdirectories = [
    p for p in sorted(books_dir.iterdir())
    if p.is_file() and BOOK_ID_FILE.match(p.name)
]

with open(output_path, mode='w') as output_file:
    print(f"found {len(subdirectories)} sources")
    for sub in subdirectories:
        print(f"\topening {sub}")
        with open(sub, mode='r') as f:
            book = json.load(f)
        title = book['title']
        format = book['formats'][0]['format']
        path = book['formats'][0]['path']
        print(f"\ttitle = {title}, format = {format}, path = {path}")
        
        source = Path(os.path.join(dump_dir, path))
        with open(source, mode='r') as f:
            html = f.read()
            soup = BeautifulSoup(html, "html.parser")
            body = soup.body
            for el in body.select("#html-reader-controls, script, style"):
                el.decompose()
            text = body.get_text(" ", strip=True)
            text = re.sub(r"\t+", "", text)
            output_file.write(text)
                