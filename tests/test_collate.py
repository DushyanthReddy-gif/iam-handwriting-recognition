from src.dataset import IAMDataset
from src.collate import collate_fn
from torch.utils.data import DataLoader

dataset = IAMDataset(
    "data/labels/words.txt",
    "data/raw/words"
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn
)

images, labels, lengths = next(iter(loader))

print("Images:", images.shape)
print("Labels:", labels.shape)
print("Lengths:", lengths)