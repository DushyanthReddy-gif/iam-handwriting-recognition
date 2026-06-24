# tests/test_labels.py

from pathlib import Path

labels = {}

ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "data" / "labels" / "words.txt", "r", encoding="utf-8") as f:
    for line in f:

        if line.startswith("#"):
            continue

        line = line.strip()

        if not line:
            continue

        parts = line.split()

        image_id = parts[0]
        word = parts[-1]

        labels[image_id] = word

print(f"Loaded {len(labels)} labels")

for i, (k, v) in enumerate(labels.items()):
    print(k, "->", v)

    if i == 10:
        break