import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.dataset import IAMDataset
dataset = IAMDataset(
    words_file="data/labels/words.txt",
    images_root="data/raw/words"
)

print("Dataset size:", len(dataset))

for i in range(5):
    image_path, label = dataset[i]

    print(image_path)
    print(label)
    print("-" * 30)