#/bin/bash

papers2zim --source=gutenberg -l en -f html --books=100-110 --lcc-shelves=all --output=./../../raw --debug

zimdump dump --dir=./dump gutenberg_en_html_selection_2026-12.zim

ls -lh output.txt