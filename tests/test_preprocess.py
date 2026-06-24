from src.dataset import IAMDataset
from src.preprocess import preprocess_image

dataset = IAMDataset(
    "data/labels/words.txt",
    "data/raw/words"
)

image, label = dataset[0]

image = preprocess_image(image)

print(image.shape)