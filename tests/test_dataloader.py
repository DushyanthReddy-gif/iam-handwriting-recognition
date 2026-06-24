from src.dataset import IAMDataset
from torch.utils.data import DataLoader

dataset = IAMDataset(
    "data/labels/words.txt",
    "data/raw/words"
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

images, labels = next(iter(loader))

print(images.shape)
print(len(labels))
print(labels[:5])