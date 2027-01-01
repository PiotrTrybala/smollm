#/bin/bash

papers2zim --source=gutenberg -l en -f html --books=100-5000 --lcc-shelves=all --output=./../../raw --debug > ../download.log 2>&1 &

zimdump dump --dir=./dump gutenberg_en_html_selection_2026-12.zim

ls -lh output.txt

modal app logs ap-p8BYB8sWcbVcJpwXVS69e3

python -c '
import modal
fn = modal.Function.from_name("gpt2-small-pretraining", "run_training")
call = fn.spawn(run_tag="v2", save_freq=5000, keep_last=1, resume=True, dry_run=False)
print("Spawned call_id:", call.object_id)
'