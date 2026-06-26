from src.dataset import IAMDataset

dataset = IAMDataset(
    "data/labels/words.txt",
    "data/raw/words"
)

image, label = dataset[0]

print("Shape:", image.shape)
print("Label:", label)