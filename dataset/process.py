from libzim.reader import Archive

archive = Archive("./raw/collection.zim")

print("Entry count:", archive.entry_count)
print(f"Main entry is at {archive.main_entry.get_item().path}")
entry = archive.main_entry
print(f"Entry {entry.title} at {entry.path} is {entry.get_item().size}b.")
print(bytes(entry.get_item().content).decode("UTF-8"))
# for entry in archive:
#     print(entry.path, entry.title)